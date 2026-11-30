"""邊下載邊處理：一次只下載一份 CT → 抽 Curia-2 特徵 → 刪掉 CT → 換下一份

硬碟裡同一時間只會有一份 CT（約 40 MB），最後留下的只有特徵（每顆結節約 9 KB）。

流程
1. 依「病人」抽樣（同一個病人的所有 CT、所有結節一起拿），惡性盡量多拿、良性抽一部分
   抽樣結果存在 selection.csv，之後重跑會沿用同一份名單
2. 每份 CT：從 Zenodo 串流下載到暫存檔 → load_1mm → 每顆結節 crop_planes → Curia-2 → 存 features/<UID>.npz → 刪暫存檔
3. 全部跑完（或 --merge-only）把 features/*.npz 合併成 curia2_features_all.npz

中斷續跑：隨時可以 Ctrl+C 或關機，重跑同一個指令會跳過已經有 features/<UID>.npz 的 CT
失敗的 CT 記在 failed.csv，重跑時會再試一次

用法
    python stream_curia2.py                     # 預設：惡性 ≥300 顆、良性 ≥600 顆
    python stream_curia2.py --limit 2           # 先試跑 2 份 CT
    python stream_curia2.py --merge-only        # 只合併已經抽好的特徵
    python stream_curia2.py --n-aug 5           # 每顆結節另外抽 5 個擴增版本的特徵（只能給訓練集用）
"""
import argparse
import os
import shutil
import time
import zlib

import numpy as np
import pandas as pd
from tqdm import tqdm

from process_curia2 import _show_check, crop_planes, extract_features, load_1mm, load_curia2
from remote_zip import open_luna25_zip

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(BASE_DIR, "data", "LUNA25_Public_Training_Development_Data.csv")
OUT_DIR = os.path.join(BASE_DIR, "data", "curia2_stream")
FEAT_DIR = os.path.join(OUT_DIR, "features")      # 每份 CT 一個 npz
TMP_DIR = os.path.join(OUT_DIR, "tmp")            # 下載中的 CT，處理完就刪
CHECK_DIR = os.path.join(OUT_DIR, "check")        # 對照圖（只存前幾張）
SELECTION_CSV = os.path.join(OUT_DIR, "selection.csv")
FAILED_CSV = os.path.join(OUT_DIR, "failed.csv")
MERGED_NPZ = os.path.join(OUT_DIR, "curia2_features_all.npz")


# 1. 依病人抽樣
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
        print(f"沿用既有抽樣名單 {SELECTION_CSV}（要重抽請加 --resample）")
    else:
        df = pd.read_csv(RAW_CSV, dtype={"PatientID": str, "SeriesInstanceUID": str})
        sel = sample_by_patient(df, args.n_malignant, args.n_benign, args.seed)
        sel.to_csv(SELECTION_CSV, index=False)
        print(f"已建立抽樣名單 {SELECTION_CSV}")
    print(f"  病人 {sel['PatientID'].nunique()} 位、CT {sel['SeriesInstanceUID'].nunique()} 份、"
          f"結節 {len(sel)} 顆（惡性 {(sel['label'] == 1).sum()}、良性 {(sel['label'] == 0).sum()}）")
    return sel


def scan_order(sel: pd.DataFrame, seed: int) -> list:
    """CT 打亂順序處理：中途停下來時，已完成的部分也會混有良性和惡性"""
    uids = sel["SeriesInstanceUID"].drop_duplicates().to_numpy()
    np.random.default_rng(seed).shuffle(uids)
    return list(uids)


# 2. 處理一份 CT
def process_scan(mha_path: str, rows: pd.DataFrame, processor, model, device,
                 pooling: str, n_aug: int, check_left: int) -> tuple[dict, int]:
    img_1mm = load_1mm(mha_path)
    feats, aug_feats = [], []
    for _, row in rows.iterrows():
        xyz = (float(row["CoordX"]), float(row["CoordY"]), float(row["CoordZ"]))
        _, planes = crop_planes(img_1mm, xyz)
        feats.append(extract_features(planes, processor, model, device, pooling))

        if check_left > 0:
            _show_check(img_1mm, xyz, planes, title=f"{row['AnnotationID']}  label={row['label']}",
                        save_path=os.path.join(CHECK_DIR, f"{row['AnnotationID']}.png"))
            check_left -= 1

        if n_aug > 0:
            # 每顆結節用固定的 seed，重跑結果一樣
            rng = np.random.default_rng(zlib.crc32(str(row["AnnotationID"]).encode()))
            aug_feats.append(np.stack([
                extract_features(crop_planes(img_1mm, xyz, augment=True, rng=rng)[1],
                                 processor, model, device, pooling)
                for _ in range(n_aug)
            ]))

    out = {
        "features": np.stack(feats).astype(np.float32),
        "labels": rows["label"].to_numpy(),
        "annotation_ids": rows["AnnotationID"].astype(str).to_numpy(),
        "patient_ids": rows["PatientID"].astype(str).to_numpy(),
    }
    if n_aug > 0:
        out["aug_features"] = np.stack(aug_feats).astype(np.float32)   # (結節數, n_aug, dim)
    return out, check_left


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


# 3. 合併
def merge(sel: pd.DataFrame):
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

    keys = ["features", "labels", "annotation_ids", "patient_ids", "series_uids"]
    if all("aug_features" in p for p in parts):
        keys.append("aug_features")
    merged = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    save_npz_atomic(MERGED_NPZ, merged)

    labels = merged["labels"]
    print(f"已合併 {len(parts)} 份 CT（還有 {missing} 份沒做）→ {MERGED_NPZ}")
    print(f"  特徵 {merged['features'].shape}，惡性 {(labels == 1).sum()}、良性 {(labels == 0).sum()}，"
          f"病人 {len(set(merged['patient_ids']))} 位")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-malignant", type=int, default=300, help="至少要幾顆惡性結節")
    ap.add_argument("--n-benign", type=int, default=600, help="至少要幾顆良性結節")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resample", action="store_true", help="忽略既有 selection.csv，重新抽樣")
    ap.add_argument("--limit", type=int, default=None, help="這次最多處理幾份 CT（試跑用）")
    ap.add_argument("--pooling", choices=["cls", "cls+mean"], default="cls")
    ap.add_argument("--n-aug", type=int, default=0, help="每顆結節另外抽幾個擴增版本（0 = 不做）")
    ap.add_argument("--check", type=int, default=20, help="存幾張對照圖檢查切的位置（0 = 不存）")
    ap.add_argument("--min-free-gb", type=float, default=2.0, help="硬碟剩餘空間低於這個值就停")
    ap.add_argument("--merge-only", action="store_true", help="不下載，只合併已經抽好的特徵")
    args = ap.parse_args()

    for d in (OUT_DIR, FEAT_DIR, TMP_DIR, CHECK_DIR):
        os.makedirs(d, exist_ok=True)
    sel = load_selection(args)

    if args.merge_only:
        merge(sel)
        return

    done = {f[:-4] for f in os.listdir(FEAT_DIR) if f.endswith(".npz")}
    todo = [u for u in scan_order(sel, args.seed) if u not in done]
    print(f"已完成 {len(done & set(sel['SeriesInstanceUID']))} 份，剩 {len(todo)} 份")
    if args.limit is not None:
        todo = todo[: args.limit]
    if not todo:
        merge(sel)
        return

    print("連線 Zenodo 讀取遠端 ZIP 目錄表...")
    zf = open_luna25_zip()
    entries = {os.path.splitext(os.path.basename(n))[0]: n for n in zf.namelist() if n.endswith(".mha")}
    not_found = [u for u in todo if u not in entries]
    for u in not_found:
        log_failed(u, KeyError("壓縮檔裡找不到這份 CT"))
    todo = [u for u in todo if u in entries]
    total_gb = sum(zf.getinfo(entries[u]).compress_size for u in todo) / 1024 ** 3
    print(f"這次要處理 {len(todo)} 份 CT，約需下載 {total_gb:.1f} GB（邊下載邊刪，不會佔硬碟）")

    processor, model, device = load_curia2()
    print(f"Curia-2 已載入（{device}），pooling={args.pooling}，n_aug={args.n_aug}")

    check_left = max(args.check - len(os.listdir(CHECK_DIR)), 0)
    n_ok = n_fail = 0
    bar = tqdm(todo, desc="CT")
    for uid in bar:
        free_gb = shutil.disk_usage(OUT_DIR).free / 1024 ** 3
        if free_gb < args.min_free_gb:
            print(f"\n硬碟只剩 {free_gb:.1f} GB，先停下來。清出空間後重跑同一個指令即可續跑。")
            break

        mha_path = os.path.join(TMP_DIR, f"{uid}.mha")
        try:
            bar.set_postfix_str("下載中")
            with zf.open(entries[uid]) as src, open(mha_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)

            bar.set_postfix_str("抽特徵")
            rows = sel[sel["SeriesInstanceUID"] == uid]
            data, check_left = process_scan(mha_path, rows, processor, model, device,
                                            args.pooling, args.n_aug, check_left)
            save_npz_atomic(os.path.join(FEAT_DIR, f"{uid}.npz"), data)
            n_ok += 1
        except KeyboardInterrupt:
            print("\n已中斷。重跑同一個指令會從這份 CT 接著做。")
            raise
        except Exception as e:
            log_failed(uid, e)
            n_fail += 1
            tqdm.write(f"失敗 {uid}：{type(e).__name__}: {e}（記在 failed.csv，重跑會再試）")
        finally:
            if os.path.exists(mha_path):
                os.remove(mha_path)

    print(f"\n這次成功 {n_ok} 份、失敗 {n_fail} 份")
    merge(sel)


if __name__ == "__main__":
    main()
