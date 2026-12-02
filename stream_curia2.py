"""邊下載邊處理：串流下載 CT → 抽 Curia-2 多尺度 / 多切面特徵 → 刪掉 CT → 換下一份

LUNA25 影像壓縮檔約 160 GB，硬碟放不下；這支程式同一時間只留 --prefetch 份 CT（每份約 40 MB），
最後留下的只有特徵（每顆結節約 55 KB × (1 + n_aug)）。

每顆結節存的特徵
    features      (結節數, 尺度數, 9 切面, 1536)        原始影像
    aug_features  (結節數, n_aug, 尺度數, 9 切面, 1536)  擴增影像（翻轉 / 旋轉 / 位移 / HU 偏移 / 雜訊），只能給訓練集
    1536 = CLS(768) + patch 平均(768)；9 切面 = 3 個正交面 + 6 個對角面；尺度預設 32 mm、64 mm
    descriptors   (結節數, 22)  衍生特徵：結節大小 / 形狀 / HU 統計（process_curia2.nodule_descriptors）
另外把每顆結節置中的 64³ HU 小方塊（原圖、1mm、int16）存在 cubes/<UID>.npz（每顆約 0.3 MB），
之後要算新的影像衍生特徵不用重新下載；--no-save-cubes 關掉
    要用哪些尺度 / 切面 / pooling，訓練時（train_head.py）再選，不用重新下載

下載和抽特徵同時進行：背景執行緒先把下幾份 CT 抓下來，主執行緒用 Curia-2 抽特徵

中斷續跑：隨時可以 Ctrl+C 或關機，重跑同一個指令會跳過已經有 features/<UID>.npz 的 CT
失敗的 CT 記在 failed.csv，重跑時會再試一次
建議用 caffeinate 防止 Mac 睡眠：caffeinate -i python stream_curia2.py

用法
    python stream_curia2.py                     # 全部 4069 份 CT（約 1～2 天，可分好幾次跑）
    python stream_curia2.py --limit 3           # 先試跑 3 份 CT
    python stream_curia2.py --sample            # 只抽一部分病人（惡性 ≥300、良性 ≥600 顆）
    python stream_curia2.py --merge-only        # 只合併已經抽好的特徵
"""
import argparse
import os
import shutil
import threading
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from process_curia2 import (DESC_NAMES, PLANES_9, _show_check, crop_planes, embed_images, load_1mm,
                            load_curia2, multiscale_views, nodule_descriptors)
from remote_zip import open_luna25_zip

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(BASE_DIR, "data", "LUNA25_Public_Training_Development_Data.csv")
OUT_DIR = os.path.join(BASE_DIR, "data", "curia2_full")
FEAT_DIR = os.path.join(OUT_DIR, "features")      # 每份 CT 一個 npz
TMP_DIR = os.path.join(OUT_DIR, "tmp")            # 下載中的 CT，處理完就刪
CUBE_DIR = os.path.join(OUT_DIR, "cubes")         # 每份 CT 一個 npz：結節置中的 64³ HU 小方塊
CHECK_DIR = os.path.join(OUT_DIR, "check")        # 對照圖（只存前幾張）
SELECTION_CSV = os.path.join(OUT_DIR, "selection.csv")
FAILED_CSV = os.path.join(OUT_DIR, "failed.csv")
SETTINGS_CSV = os.path.join(OUT_DIR, "settings.csv")
MERGED_NPZ = os.path.join(OUT_DIR, "curia2_features_all.npz")
DESCRIPTOR_VERSION = "v1"      # 改了 nodule_descriptors 就改這個，避免新舊衍生特徵混在一起


# 1. 要處理哪些結節
def sample_by_patient(df: pd.DataFrame, n_malignant: int, n_benign: int, seed: int) -> pd.DataFrame:
    """
    先隨機挑「有惡性結節的病人」，直到惡性結節數 ≥ n_malignant
    再從「完全沒有惡性結節的病人」隨機挑，直到良性結節總數 ≥ n_benign
    挑中的病人，他所有的 CT、所有結節都會一起拿（之後才能依病人分練習 / 考試）
    """
    rng = np.random.default_rng(seed)

    malig_count = df[df["label"] == 1].groupby("PatientID").size()
    malig_pts = malig_count.index.to_numpy()
    rng.shuffle(malig_pts)
    cum = malig_count[malig_pts].cumsum().to_numpy()
    chosen_m = malig_pts[: np.searchsorted(cum, n_malignant) + 1]

    benign_from_m = int(((df["PatientID"].isin(chosen_m)) & (df["label"] == 0)).sum())
    benign_count = df[~df["PatientID"].isin(malig_count.index)].groupby("PatientID").size()
    benign_pts = benign_count.index.to_numpy()
    rng.shuffle(benign_pts)
    cum = benign_count[benign_pts].cumsum().to_numpy()
    need = max(n_benign - benign_from_m, 0)
    chosen_b = benign_pts[: np.searchsorted(cum, need) + 1] if need > 0 else benign_pts[:0]

    return df[df["PatientID"].isin(np.concatenate([chosen_m, chosen_b]))].reset_index(drop=True)


def load_selection(args) -> pd.DataFrame:
    if os.path.exists(SELECTION_CSV) and not args.resample:
        sel = pd.read_csv(SELECTION_CSV, dtype={"PatientID": str, "SeriesInstanceUID": str})
        print(f"沿用既有名單 {SELECTION_CSV}（要重建請加 --resample）")
    else:
        df = pd.read_csv(RAW_CSV, dtype={"PatientID": str, "SeriesInstanceUID": str})
        sel = sample_by_patient(df, args.n_malignant, args.n_benign, args.seed) if args.sample else df
        sel.to_csv(SELECTION_CSV, index=False)
        print(f"已建立名單 {SELECTION_CSV}（{'抽樣' if args.sample else '全部資料'}）")
    print(f"  病人 {sel['PatientID'].nunique()} 位、CT {sel['SeriesInstanceUID'].nunique()} 份、"
          f"結節 {len(sel)} 顆（惡性 {(sel['label'] == 1).sum()}、良性 {(sel['label'] == 0).sum()}）")
    return sel


def check_settings(args):
    """尺度 / n_aug / denoise 改了，舊的特徵檔就不能跟新的合併，所以第一次跑時記下來，之後比對"""
    cur = {"scales": ",".join(map(str, args.scales)), "n_aug": str(args.n_aug),
           "denoise": str(args.denoise), "descriptors": DESCRIPTOR_VERSION}
    if os.path.exists(SETTINGS_CSV):
        old = pd.read_csv(SETTINGS_CSV, dtype=str, keep_default_na=False).iloc[0].to_dict()
        if old != cur:
            raise SystemExit(f"設定跟之前不同：之前 {old}，這次 {cur}。\n"
                             f"要沿用請改回原本的參數；要重抽請換資料夾或刪掉 {FEAT_DIR}")
    else:
        pd.DataFrame([cur]).to_csv(SETTINGS_CSV, index=False)


def scan_order(sel: pd.DataFrame, seed: int) -> list:
    """CT 打亂順序處理：中途停下來時，已完成的部分也會混有良性和惡性"""
    uids = sel["SeriesInstanceUID"].drop_duplicates().to_numpy()
    np.random.default_rng(seed).shuffle(uids)
    return list(uids)


# 2. 下載（背景執行緒；每個執行緒有自己的雲端 ZIP 連線）
_local = threading.local()


def download(uid: str, entry: str) -> str:
    if not hasattr(_local, "zf"):
        _local.zf = open_luna25_zip()
    path = os.path.join(TMP_DIR, f"{uid}.mha")
    with _local.zf.open(entry) as src, open(path + ".part", "wb") as dst:
        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
    os.replace(path + ".part", path)
    return path


# 3. 處理一份 CT
def process_scan(mha_path: str, rows: pd.DataFrame, processor, model, device,
                 args, check_left: int) -> tuple[dict, int]:
    img_1mm = load_1mm(mha_path)
    n_s, n_p = len(args.scales), len(PLANES_9)
    feats, aug_feats, descs, cubes = [], [], [], []
    for _, row in rows.iterrows():
        xyz = (float(row["CoordX"]), float(row["CoordY"]), float(row["CoordZ"]))
        # 每顆結節用固定的 seed，重跑結果一樣
        rng = np.random.default_rng(zlib.crc32(str(row["AnnotationID"]).encode()))
        views, base = multiscale_views(img_1mm, xyz, args.scales, args.n_aug, rng, args.denoise,
                                       return_cube=True)
        descs.append(nodule_descriptors(base))
        cubes.append(to_int16(base))
        emb = embed_images([im for v in views for im in v], processor, model, device)
        emb = emb.reshape(args.n_aug + 1, n_s, n_p, -1).astype(np.float16)
        feats.append(emb[0])
        aug_feats.append(emb[1:])

        if check_left > 0:
            _, planes = crop_planes(img_1mm, xyz)
            _show_check(img_1mm, xyz, planes, title=f"{row['AnnotationID']}  label={row['label']}",
                        save_path=os.path.join(CHECK_DIR, f"{row['AnnotationID']}.png"))
            check_left -= 1

    out = {
        "features": np.stack(feats),
        "descriptors": np.stack(descs),
        "labels": rows["label"].to_numpy(),
        "annotation_ids": rows["AnnotationID"].astype(str).to_numpy(),
        "patient_ids": rows["PatientID"].astype(str).to_numpy(),
    }
    if args.n_aug > 0:
        out["aug_features"] = np.stack(aug_feats)
    return out, np.stack(cubes), check_left


def to_int16(hu: np.ndarray) -> np.ndarray:
    return np.clip(np.round(hu), -1024, 3071).astype(np.int16)


def cubes_only(mha_path: str, rows: pd.DataFrame, args) -> np.ndarray:
    """只切小方塊（給「特徵已經有、小方塊還沒存」的 CT 補做，不跑 Curia-2）
    跟 multiscale_views 的原圖完全同一個切法（置中、不擴增）"""
    img_1mm = load_1mm(mha_path)
    big = max(args.scales)
    return np.stack([
        to_int16(crop_planes(img_1mm, (float(r["CoordX"]), float(r["CoordY"]), float(r["CoordZ"])),
                             crop_size=int(big * 1.5), out_size=big)[0])
        for _, r in rows.iterrows()])


def save_cubes(uid: str, cubes: np.ndarray, rows: pd.DataFrame):
    path = os.path.join(CUBE_DIR, f"{uid}.npz")
    with open(path + ".part", "wb") as f:
        np.savez_compressed(f, cubes=cubes, annotation_ids=rows["AnnotationID"].astype(str).to_numpy())
    os.replace(path + ".part", path)


def save_npz_atomic(path: str, data: dict):
    """先寫暫存檔再改名：寫到一半被中斷也不會留下壞掉的檔案"""
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        np.savez(f, **data)
    os.replace(tmp, path)


def log_failed(uid: str, err: Exception):
    new = not os.path.exists(FAILED_CSV)
    with open(FAILED_CSV, "a") as f:
        if new:
            f.write("SeriesInstanceUID,time,error\n")
        msg = str(err).replace("\n", " ").replace(",", " ")[:300]
        f.write(f"{uid},{time.strftime('%Y-%m-%d %H:%M:%S')},{type(err).__name__}: {msg}\n")


# 4. 合併
def merge(sel: pd.DataFrame, scales):
    parts, missing = [], 0
    for uid in sel["SeriesInstanceUID"].drop_duplicates():
        p = os.path.join(FEAT_DIR, f"{uid}.npz")
        if not os.path.exists(p):
            missing += 1
            continue
        with np.load(p, allow_pickle=True) as d:
            parts.append({k: d[k] for k in d.files} | {"series_uids": np.array([uid] * len(d["labels"]))})
    if not parts:
        print("還沒有任何特徵可以合併")
        return

    keys = ["features", "descriptors", "labels", "annotation_ids", "patient_ids", "series_uids"]
    if all("aug_features" in p for p in parts):
        keys.append("aug_features")
    merged = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    merged["scales"] = np.array(scales)
    merged["plane_names"] = np.array(PLANES_9)
    merged["desc_names"] = np.array(DESC_NAMES)
    save_npz_atomic(MERGED_NPZ, merged)

    labels = merged["labels"]
    print(f"已合併 {len(parts)} 份 CT（還有 {missing} 份沒做）→ {MERGED_NPZ}")
    print(f"  特徵 {merged['features'].shape}，惡性 {(labels == 1).sum()}、良性 {(labels == 0).sum()}，"
          f"病人 {len(set(merged['patient_ids']))} 位")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true", help="只抽一部分病人（預設是全部資料）")
    ap.add_argument("--n-malignant", type=int, default=300, help="--sample 時至少要幾顆惡性結節")
    ap.add_argument("--n-benign", type=int, default=600, help="--sample 時至少要幾顆良性結節")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resample", action="store_true", help="忽略既有 selection.csv，重新建立名單")
    ap.add_argument("--limit", type=int, default=None, help="這次最多處理幾份 CT（試跑用）")
    ap.add_argument("--scales", type=int, nargs="+", default=[32, 64], help="切幾 mm 的方塊（可多個）")
    ap.add_argument("--n-aug", type=int, default=3, help="每顆結節另外抽幾個擴增版本（0 = 不做）")
    ap.add_argument("--denoise", choices=["median", "bilateral", "curvature"], default=None,
                    help="影像增強：抽特徵前先去雜訊（預設不做）")
    ap.add_argument("--prefetch", type=int, default=3, help="最多先下載幾份 CT 等著處理")
    ap.add_argument("--workers", type=int, default=2, help="同時下載幾份")
    ap.add_argument("--check", type=int, default=20, help="存幾張對照圖檢查切的位置（0 = 不存）")
    ap.add_argument("--min-free-gb", type=float, default=2.0, help="硬碟剩餘空間低於這個值就停")
    ap.add_argument("--merge-only", action="store_true", help="不下載，只合併已經抽好的特徵")
    ap.add_argument("--no-save-cubes", action="store_true", help="不存 64³ 小方塊")
    args = ap.parse_args()
    args.scales = sorted(set(args.scales))

    for d in (OUT_DIR, FEAT_DIR, TMP_DIR, CHECK_DIR, CUBE_DIR):
        os.makedirs(d, exist_ok=True)
    for f in os.listdir(TMP_DIR):          # 上次中斷留下的半成品
        os.remove(os.path.join(TMP_DIR, f))
    sel = load_selection(args)

    if args.merge_only:
        merge(sel, args.scales)
        return
    check_settings(args)

    done = {f[:-4] for f in os.listdir(FEAT_DIR) if f.endswith(".npz")}
    have_cube = {f[:-4] for f in os.listdir(CUBE_DIR) if f.endswith(".npz")}
    need_cube = set() if args.no_save_cubes else done - have_cube     # 特徵有了、只差小方塊
    todo = [u for u in scan_order(sel, args.seed) if u not in done or u in need_cube]
    n_cube_only = len(set(todo) & need_cube)
    print(f"已完成 {len(done & set(sel['SeriesInstanceUID']))} 份，剩 {len(todo)} 份"
          + (f"（其中 {n_cube_only} 份只補存小方塊，不跑 Curia-2）" if n_cube_only else ""))
    if args.limit is not None:
        todo = todo[: args.limit]
    if not todo:
        merge(sel, args.scales)
        return

    print("連線 Zenodo 讀取遠端 ZIP 目錄表...")
    zf = open_luna25_zip()
    entries = {os.path.splitext(os.path.basename(n))[0]: n for n in zf.namelist() if n.endswith(".mha")}
    for u in [u for u in todo if u not in entries]:
        log_failed(u, KeyError("壓縮檔裡找不到這份 CT"))
    todo = [u for u in todo if u in entries]
    total_gb = sum(zf.getinfo(entries[u]).compress_size for u in todo) / 1024 ** 3
    print(f"這次要處理 {len(todo)} 份 CT，約需下載 {total_gb:.1f} GB（邊下載邊刪，不會佔硬碟）")

    processor, model, device = load_curia2()
    n_img = len(args.scales) * len(PLANES_9) * (1 + args.n_aug)
    print(f"Curia-2 已載入（{device}），尺度 {args.scales} mm × 9 切面 × (1 + {args.n_aug} 擴增) "
          f"= 每顆結節 {n_img} 張，denoise={args.denoise}")

    check_left = max(args.check - len(os.listdir(CHECK_DIR)), 0)
    n_ok = n_fail = 0
    queue, it = deque(), iter(todo)
    bar = tqdm(total=len(todo), desc="CT")
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        while True:
            while len(queue) < args.prefetch:
                uid = next(it, None)
                if uid is None:
                    break
                queue.append((uid, pool.submit(download, uid, entries[uid])))
            if not queue:
                break

            free_gb = shutil.disk_usage(OUT_DIR).free / 1024 ** 3
            if free_gb < args.min_free_gb:
                tqdm.write(f"硬碟只剩 {free_gb:.1f} GB，先停下來。清出空間後重跑同一個指令即可續跑。")
                break

            uid, fut = queue.popleft()
            mha_path = os.path.join(TMP_DIR, f"{uid}.mha")
            try:
                bar.set_postfix_str("等下載")
                fut.result()
                bar.set_postfix_str("抽特徵")
                rows = sel[sel["SeriesInstanceUID"] == uid]
                if uid in need_cube:
                    bar.set_postfix_str("補小方塊")
                    save_cubes(uid, cubes_only(mha_path, rows, args), rows)
                else:
                    data, cubes, check_left = process_scan(mha_path, rows, processor, model, device,
                                                           args, check_left)
                    if not args.no_save_cubes:
                        save_cubes(uid, cubes, rows)
                    save_npz_atomic(os.path.join(FEAT_DIR, f"{uid}.npz"), data)
                n_ok += 1
            except Exception as e:
                log_failed(uid, e)
                n_fail += 1
                tqdm.write(f"失敗 {uid}：{type(e).__name__}: {e}（記在 failed.csv，重跑會再試）")
            finally:
                if os.path.exists(mha_path):
                    os.remove(mha_path)
                bar.update(1)
    except KeyboardInterrupt:
        print("\n已中斷。重跑同一個指令會從沒做完的 CT 接著做。")
    finally:
        bar.close()
        for _, f in queue:
            f.cancel()
        pool.shutdown(wait=False, cancel_futures=True)

    print(f"\n這次成功 {n_ok} 份、失敗 {n_fail} 份")
    merge(sel, args.scales)


if __name__ == "__main__":
    main()
