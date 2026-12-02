"""把一顆結節從「原始 CT」到「Curia-2 特徵向量」的每一步畫出來，搞清楚每一步在做什麼

流程跟 stream_curia2.py 完全一樣（同一個亂數 seed），最後還會跟已存的特徵比對，確認一致。
CT 會下載到 data/curia2_full/inspect/（約 40 MB / 份，看完可以刪），圖存在 inspect/<AnnotationID>/

輸出的圖
    01_raw.png          原始 CT：標註位置、原始解析度、HU 分佈（掃描範圍外的 -3024 / -2048）
    02_resample.png     截掉掃描範圍外的值 + 重採樣到 1mm：前後對照（冠狀面原本會被壓扁）
    03_crop96.png       以結節為中心切 96³ 方塊（多留邊給旋轉用）
    04_augment.png      原圖（置中切 64³）vs 3 個擴增版本，以及每個版本的 HU 分佈
    04b_augment_steps.png  擴增逐步拆解：翻轉 → 旋轉 + 位移 → HU 偏移 → 雜訊，附差異圖和抽到的數值
    05_denoise.png      影像增強（去雜訊）：none / median / bilateral / curvature 對照（預設流程沒開）
    06_planes.png       特徵擴充：2 個尺度（32、64 mm）× 9 個切面 = 18 張，真正送進模型的就是這些
    07_processor.png    Curia-2 processor 處理後模型實際看到的 512×512 影像（截到 -1000 以上、z-score）
    08_embedding.png    每張切面得到的 1536 維向量，以及原圖 / 擴增版本之間的相似度
    09_descriptors.png  衍生特徵：分割出來的結節（紅線）、量到的大小 / 形狀 / HU

用法
    python inspect_steps.py                         # 已經抽好特徵的前 3 顆結節
    python inspect_steps.py 128996_1_20000102       # 指定 AnnotationID（可多個）
    python inspect_steps.py --no-model              # 只畫影像處理步驟，不跑 Curia-2（快）
"""
import argparse
import os
import zlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk

from process import augmentation
from process_curia2 import DESC_NAMES, PLANES_9, cube_to_9planes, denoise_cube, load_1mm, nodule_descriptors

plt.rcParams["font.family"] = ["Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FULL_DIR = os.path.join(BASE_DIR, "data", "curia2_full")
FEAT_DIR = os.path.join(FULL_DIR, "features")
INSPECT_DIR = os.path.join(FULL_DIR, "inspect")
RAW_CSV = os.path.join(BASE_DIR, "data", "LUNA25_Public_Training_Development_Data.csv")
SCALES, N_AUG, CROP, OUT = (32, 64), 3, 96, 64
LUNG = dict(cmap="gray", vmin=-1350, vmax=150)      # 顯示用肺窗；送進模型的仍是原始 HU


def save(fig, path):
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  {os.path.relpath(path, BASE_DIR)}")


def get_ct(uid: str) -> str:
    path = os.path.join(INSPECT_DIR, f"{uid}.mha")
    if os.path.exists(path):
        return path
    from remote_zip import open_luna25_zip
    print(f"  下載 {uid} ...")
    zf = open_luna25_zip()
    entry = next(n for n in zf.namelist() if n.endswith(f"{uid}.mha"))
    with zf.open(entry) as src, open(path + ".part", "wb") as dst:
        while chunk := src.read(4 * 1024 * 1024):
            dst.write(chunk)
    os.replace(path + ".part", path)
    return path


def ortho(cube):
    c = cube.shape[0] // 2
    return cube[c], np.flipud(cube[:, c]), np.flipud(cube[:, :, c])


def crop96(img_1mm, xyz):
    """同 process_curia2.crop_planes 的第 2～3 步"""
    vi = np.array(img_1mm.TransformPhysicalPointToIndex(xyz))
    vol = sitk.GetArrayFromImage(img_1mm)
    h = CROP // 2
    vol = np.pad(vol, h, constant_values=-1024)
    vi = vi + h
    return vol[vi[2] - h:vi[2] + h, vi[1] - h:vi[1] + h, vi[0] - h:vi[0] + h]


def inspect(row, out, run_model, model_bundle):
    ann, uid = row["AnnotationID"], row["SeriesInstanceUID"]
    xyz = (float(row["CoordX"]), float(row["CoordY"]), float(row["CoordZ"]))
    label = "惡性" if row["label"] == 1 else "良性"
    tag = f"{ann}（{label}）"
    mha = get_ct(uid)

    # ---- 01 原始 ----
    raw = sitk.ReadImage(mha)
    arr = sitk.GetArrayFromImage(raw)
    x, y, z = raw.TransformPhysicalPointToIndex(xyz)
    sp = raw.GetSpacing()
    fig, ax = plt.subplots(1, 3, layout="constrained", figsize=(17, 5.5))
    ax[0].imshow(arr[z], **LUNG)
    ax[0].add_patch(plt.Rectangle((x - 32 / sp[0], y - 32 / sp[1]), 64 / sp[0], 64 / sp[1], fill=False, ec="r"))
    ax[0].axhline(y, color="c", lw=0.6, ls=":")
    ax[0].set(title=f"① axial 第 {z} 張（紅框 ≈ 64 mm，青線 = 中間圖切的位置）",
              xlabel="x 格數（病人右 → 左）", ylabel="y 格數（胸前 → 背後）")
    # 每格畫成一樣大（不依 mm），z 只有 159 格，所以看起來是扁的
    ax[1].imshow(arr[:, y], **LUNG, origin="lower")
    ax[1].axhline(z, color="r", lw=0.8, label=f"左圖那一張（第 {z} 張）")
    ax[1].plot(x, z, "r+", ms=12)
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].set(title=f"② coronal（每格 {sp[0]:.2f} mm 寬 × {sp[2]:.1f} mm 高，照格數畫就被壓扁）",
              xlabel="x 格數（病人右 → 左）", ylabel="z：第幾張（往上 = 往頭）")
    ax[2].hist(arr.ravel(), bins=200, color="gray")
    ax[2].set_yscale("log")
    ax[2].set(title="③ 整份 CT 所有格子的 HU 分佈", xlabel="HU", ylabel="格子數（log 刻度）")
    for v, t, c in [(-1024, "-1024 空氣（身體外）", "r"), (-850, "≈ -850 肺", "b"),
                    (0, "≈ 0 水 / 軟組織", "g"), (300, "> 300 骨頭", "orange")]:
        ax[2].axvline(v, color=c, ls="--", lw=1, label=t)
    ax[2].legend(fontsize=8)
    fig.suptitle(f"01 原始 CT  {tag}\n大小 {raw.GetSize()}（x, y, z），間距 {tuple(round(s, 3) for s in sp)} mm，"
                 f"HU 範圍 {arr.min()} ~ {arr.max()}")
    save(fig, os.path.join(out, "01_raw.png"))

    # ---- 02 clamp + 1mm ----
    img = load_1mm(mha)
    a1 = sitk.GetArrayFromImage(img)
    x1, y1, z1 = img.TransformPhysicalPointToIndex(xyz)
    fig, ax = plt.subplots(2, 3, layout="constrained", figsize=(17, 11),
                           gridspec_kw={"height_ratios": [1.6, 1]})
    ax[0, 0].imshow(a1[z1], **LUNG)
    ax[0, 0].plot(x1, y1, "r+", ms=14)
    ax[0, 0].set(title=f"axial（1 mm）第 {z1} 張", xlabel="x（mm）", ylabel="y（mm）")
    ax[0, 1].imshow(a1[:, y1], **LUNG, origin="lower")
    ax[0, 1].plot(x1, z1, "r+", ms=14)
    ax[0, 1].set(title="coronal（1 mm，比例正確了，跟 01 中間那張比）", xlabel="x（mm）", ylabel="z（mm，往上 = 往頭）")
    ax[0, 2].imshow(a1[:, :, x1], **LUNG, origin="lower")
    ax[0, 2].plot(y1, z1, "r+", ms=14)
    ax[0, 2].set(title="sagittal（1 mm，從病人左側看，左 = 胸前）", xlabel="y（mm）", ylabel="z（mm）")

    # 下排：結節附近 54 × 20 mm 放大，看重採樣前後每一格長什麼樣
    hz, hx = 10, 27
    zr = slice(max(z - int(hz / sp[2]), 0), z + int(hz / sp[2]) + 1)
    xr = slice(max(x - int(hx / sp[0]), 0), x + int(hx / sp[0]) + 1)
    patch = arr[zr, y, xr]
    ax[1, 0].imshow(patch, **LUNG, origin="lower", interpolation="nearest")
    ax[1, 0].plot(x - xr.start, z - zr.start, "r+", ms=14)
    ax[1, 0].set(title=f"重採樣前：照「格數」畫（{patch.shape[1]} × {patch.shape[0]} 格）\n上下被壓扁，結節看起來是扁的",
                 xlabel="x 格數", ylabel="z 格數")
    ax[1, 1].imshow(patch, **LUNG, origin="lower", interpolation="nearest", aspect=sp[2] / sp[0])
    ax[1, 1].plot(x - xr.start, z - zr.start, "r+", ms=14)
    ax[1, 1].set(title=f"重採樣前：照「mm」畫（每格 {sp[0]:.2f} 寬 × {sp[2]:.1f} 高）\n比例對了，但看得到一條條 {sp[2]:.0f} mm 高的橫格",
                 xlabel="x 格數", ylabel="z 格數")
    p1 = a1[max(z1 - hz, 0):z1 + hz + 1, y1, max(x1 - hx, 0):x1 + hx + 1]
    ax[1, 2].imshow(p1, **LUNG, origin="lower", interpolation="nearest")
    ax[1, 2].plot(x1 - max(x1 - hx, 0), z1 - max(z1 - hz, 0), "r+", ms=14)
    ax[1, 2].set(title=f"重採樣後：每格 1 × 1 mm（{p1.shape[1]} × {p1.shape[0]} 格）\n格子中間的值用前後兩格按距離內插補出來",
                 xlabel="x（mm）", ylabel="z（mm）")
    fig.suptitle(f"02 低於 -1024 的值統一成 -1024 → 重採樣成每格 1×1×1 mm（線性內插）  {tag}\n"
                 f"大小 {raw.GetSize()} 格 × 間距 {tuple(round(s, 2) for s in sp)} mm → {img.GetSize()} 格 × 1 mm"
                 f"（實際大小不變：{raw.GetSize()[0]}×{sp[0]:.2f} ≈ {img.GetSize()[0]} mm、"
                 f"{raw.GetSize()[2]}×{sp[2]:.1f} ≈ {img.GetSize()[2]} mm）")
    save(fig, os.path.join(out, "02_resample.png"))

    # ---- 03 crop 96 ----
    big = crop96(img, xyz)
    fig, ax = plt.subplots(1, 3, layout="constrained", figsize=(13, 4.5))
    for a, im, t in zip(ax, ortho(big), ("axial", "coronal", "sagittal")):
        a.imshow(im, **LUNG)
        a.add_patch(plt.Rectangle((15.5, 15.5), 64, 64, fill=False, ec="y", ls="--"))
        a.set_title(t)
    fig.suptitle(f"03 以結節為中心切 96³ mm 方塊  {tag}\n黃框 = 最後要的 64³；外圍多留的邊是給旋轉用，轉完四角才不會補到空白")
    save(fig, os.path.join(out, "03_crop96.png"))

    # ---- 04 擴增（跟 stream_curia2.py 同一個 seed）----
    rng = np.random.default_rng(zlib.crc32(str(ann).encode()))
    s = (CROP - OUT) // 2
    cubes = [big[s:s + OUT, s:s + OUT, s:s + OUT]]
    recs = [{} for _ in range(N_AUG)]
    cubes += [augmentation(big, rng=rng, out_size=OUT, record=r) for r in recs]
    names = ["原圖（置中切 64³）"] + [f"擴增 {k}" for k in range(1, N_AUG + 1)]
    fig, ax = plt.subplots(4, len(cubes), layout="constrained", figsize=(4 * len(cubes), 15))
    for j, (cb, nm) in enumerate(zip(cubes, names)):
        for i, (im, t) in enumerate(zip(ortho(cb), ("axial", "coronal", "sagittal"))):
            ax[i, j].imshow(im, **LUNG)
            ax[i, j].set_title(f"{nm}  {t}", fontsize=9)
            ax[i, j].axis("off")
        ax[3, j].hist(cb.ravel(), bins=100, range=(-1200, 400), color="gray")
        ax[3, j].set_title(f"HU 平均 {cb.mean():.0f}", fontsize=9)
    fig.suptitle(f"04 影像擴增（只給訓練集）  {tag}\n每個版本隨機：x/y/z 翻轉、axial 平面任意角度旋轉、中心偏移 ±2 mm、"
                 f"整體 HU ±20、高斯雜訊 σ=20 HU\n結節本身沒變（良惡性不變），只是「換個角度、換台機器」看它")
    save(fig, os.path.join(out, "04_augment.png"))

    # ---- 04b 擴增逐步拆解 ----
    axis_name = {0: "上下", 1: "前後", 2: "左右"}
    c = OUT // 2
    fig, ax = plt.subplots(N_AUG, 7, layout="constrained", figsize=(26, 4.2 * N_AUG))
    for k, r in enumerate(recs):
        fc = r["flipped_cube"][s:s + OUT, s:s + OUT, s:s + OUT]
        flips = "、".join(axis_name[a] for a in r["flip_axes"]) or "沒翻"
        ax_deg = r["angles_deg"]
        t = r["translation_mm"]
        panels = [
            (cubes[0][c], "① 原圖（置中 64³）"),
            (fc[c], f"② 翻轉：{flips}"),
            (r["geom"][c], f"③ 旋轉 {ax_deg[2]:+.0f}°、位移 ({t[0]:+.1f}, {t[1]:+.1f}, {t[2]:+.1f}) mm"),
            (r["after_shift"][c], f"④ 整體 HU {r['hu_shift']:+.1f}"),
            (cubes[k + 1][c], f"⑤ 加雜訊 σ=20（最終）"),
        ]
        for j, (im, title) in enumerate(panels):
            ax[k, j].imshow(im, **LUNG)
            ax[k, j].set_title(title, fontsize=9)
            ax[k, j].axis("off")
        # 差異圖：這一步減上一步，肉眼看不到的 ±20 HU 在這裡才看得出來
        d_shift = r["after_shift"][c] - r["geom"][c]
        d_noise = cubes[k + 1][c] - r["after_shift"][c]
        for j, (d, title) in enumerate([(d_shift, f"④−③：每格都 {r['hu_shift']:+.1f} HU（整片同一個顏色）"),
                                        (d_noise, f"⑤−④：每格隨機 ±，標準差 {d_noise.std():.1f} HU")], start=5):
            im = ax[k, j].imshow(d, cmap="coolwarm", vmin=-60, vmax=60)
            ax[k, j].set_title(title, fontsize=9)
            ax[k, j].axis("off")
        ax[k, 0].text(-8, c, f"擴增 {k + 1}", rotation=90, va="center", ha="right", fontsize=13)
    fig.colorbar(im, ax=ax[:, 5:], shrink=0.6, label="差多少 HU")
    fig.suptitle(f"04b 擴增逐步拆解（axial 中間那張）  {tag}\n"
                 f"每個版本 5 步全都有做，只是隨機抽的數值不同；④⑤ 只差 ±20 HU，肺窗下 1500 HU 才從黑到白，"
                 f"20 HU ≈ 1.3% 灰階，肉眼看不出來 → 看右邊兩張差異圖")
    save(fig, os.path.join(out, "04b_augment_steps.png"))

    # ---- 05 去雜訊 ----
    methods = [None, "median", "bilateral", "curvature"]
    fig, ax = plt.subplots(2, 4, layout="constrained", figsize=(16, 8))
    c = OUT // 2
    for j, m in enumerate(methods):
        d = denoise_cube(cubes[1], m)       # 拿有加雜訊的擴增 1 來看比較明顯
        ax[0, j].imshow(d[c], **LUNG)
        ax[0, j].set_title(m or "不做")
        ax[1, j].imshow(d[c, c - 16:c + 16, c - 16:c + 16], **LUNG)
        ax[1, j].set_title("中心放大 32 mm")
        for a in ax[:, j]:
            a.axis("off")
    fig.suptitle(f"05 影像增強：去雜訊對照（用擴增 1）  {tag}\n預設流程沒開（--denoise），去太多會把毛刺、細血管這些惡性線索也抹掉")
    save(fig, os.path.join(out, "05_denoise.png"))

    # ---- 06 多尺度 × 9 切面 ----
    imgs = []
    fig, ax = plt.subplots(len(SCALES), 9, layout="constrained", figsize=(22, 5.5))
    for i, sc in enumerate(SCALES):
        o = (OUT - sc) // 2
        planes = cube_to_9planes(cubes[0][o:o + sc, o:o + sc, o:o + sc])
        imgs += planes
        for j, (p, nm) in enumerate(zip(planes, PLANES_9)):
            ax[i, j].imshow(p, **LUNG)
            ax[i, j].set_title(f"{sc} mm  {nm}", fontsize=8)
            ax[i, j].axis("off")
    fig.suptitle(f"06 特徵擴充：{len(SCALES)} 個尺度 × 9 個切面（原圖）  {tag}\n"
                 f"32 mm 看結節本身細節，64 mm 看結節跟周圍組織；前 3 張正交面、後 6 張是穿過中心的對角面\n"
                 f"每個擴增版本也一樣切這 18 張 → 每顆結節共 {len(SCALES) * 9 * (1 + N_AUG)} 張送進模型")
    save(fig, os.path.join(out, "06_planes.png"))

    # ---- 09 衍生特徵（不需要模型）----
    vec, comp = nodule_descriptors(cubes[0], return_mask=True)
    d = dict(zip(DESC_NAMES, vec))
    fig, ax = plt.subplots(1, 4, layout="constrained", figsize=(20, 5.2),
                           gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    mask_planes = ortho(comp.astype(float)) if comp is not None else [None] * 3
    for a, im, mk, t in zip(ax[:3], ortho(cubes[0]), mask_planes, ("axial", "coronal", "sagittal")):
        a.imshow(im, **LUNG)
        if mk is not None and mk.any():
            a.contour(mk, levels=[0.5], colors="r", linewidths=1.2)
        a.add_patch(plt.Circle((OUT // 2, OUT // 2), 10, fill=False, ec="c", ls=":"))
        a.set_title(f"{t}（紅線 = 分割，青圈 = 半徑 10 mm 球）", fontsize=9)
        a.axis("off")
    ax[3].axis("off")
    groups = [("大小 / 形狀", ["found", "seg_method", "attached_wall", "eq_diameter", "feret_diameter",
                               "log_volume", "elongation", "flatness", "roundness"]),
              ("分割區 HU", ["seg_mean", "seg_std", "seg_p90", "seg_frac_solid"]),
              ("球體 HU（不用分割）", ["ball3_mean", "ball5_mean", "ball5_frac_solid",
                                     "ball10_mean", "ball10_frac_solid", "ball10_frac_dense"])]
    lines = []
    for g, keys in groups:
        lines.append(f"【{g}】")
        lines += [f"  {k:<16}{d[k]:>9.2f}" for k in keys]
    ax[3].text(0, 1, "\n".join(lines), va="top", family=["Menlo", "Heiti TC"], fontsize=9)
    how = ["HU > -500 + 切掉細血管", "HU > -500（結節太小，不切）", "HU > -650（毛玻璃）", "找不到"][int(d["seg_method"])]
    wall = "，貼著胸壁 / 縱膈" if d["attached_wall"] else ""
    fig.suptitle(f"09 衍生特徵  {tag}\n分割方式：{how}（滾球法排除胸壁 + 分水嶺切開血管）；"
                 f"等效直徑 {d['eq_diameter']:.1f} mm、最大徑 {d['feret_diameter']:.1f} mm{wall}")
    save(fig, os.path.join(out, "09_descriptors.png"))

    if not run_model:
        return

    # ---- 07 processor ----
    import torch
    from process_curia2 import embed_images
    processor, model, device = model_bundle
    pv = processor([imgs[0], imgs[9]], return_tensors="pt")["pixel_values"].numpy()
    fig, ax = plt.subplots(2, 3, layout="constrained", figsize=(15, 9.5))
    for i, (src, t) in enumerate([(imgs[0], "32 mm axial"), (imgs[9], "64 mm axial")]):
        ax[i, 0].imshow(src, **LUNG)
        ax[i, 0].set_title(f"{t}：輸入 {src.shape}，HU")
        ax[i, 1].imshow(pv[i, 0], cmap="gray")
        ax[i, 1].set_title(f"模型看到的：{pv.shape[-2:]}，範圍 {pv[i, 0].min():.1f} ~ {pv[i, 0].max():.1f}")
        for a in ax[i, :2]:
            a.axis("off")
        ax[i, 2].hist(pv[i, 0].ravel(), bins=100, color="gray")
        ax[i, 2].set_title("z-score 後的分佈")
    fig.suptitle(f"07 Curia-2 processor  {tag}\n放大到 512×512（bicubic）→ 低於 -1000 截掉 → 每張各自減平均除標準差 → "
                 f"切成 32×32 = 1024 個 16×16 的小塊")
    save(fig, os.path.join(out, "07_processor.png"))

    # ---- 08 embedding ----
    views = []
    for cb in cubes:
        v = []
        for sc in SCALES:
            o = (OUT - sc) // 2
            v += cube_to_9planes(cb[o:o + sc, o:o + sc, o:o + sc])
        views.append(v)
    emb = embed_images([im for v in views for im in v], processor, model, device)
    emb = emb.reshape(len(views), len(SCALES), 9, -1)

    stored = os.path.join(FEAT_DIR, f"{uid}.npz")
    check = ""
    if os.path.exists(stored):
        with np.load(stored, allow_pickle=True) as d:
            k = list(d["annotation_ids"]).index(ann)
            ref = np.concatenate([d["features"][k][None], d["aug_features"][k]]).astype(np.float32)
        cos = np.sum(ref * emb, -1) / (np.linalg.norm(ref, axis=-1) * np.linalg.norm(emb, axis=-1))
        check = f"\n跟 stream_curia2.py 存的特徵比對：餘弦相似度最低 {cos.min():.4f}（1 = 完全一樣）"

    def norm(a):
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    flat = norm(emb.reshape(len(views), -1))        # 每個 view 整個串起來
    sim_views = flat @ flat.T
    per_img = norm(emb[0].reshape(-1, emb.shape[-1]))
    sim_planes = per_img @ per_img.T
    fig = plt.figure(layout="constrained", figsize=(20, 6.5))
    g = fig.add_gridspec(1, 3, width_ratios=[2.2, 1, 1.3])
    a0 = fig.add_subplot(g[0])
    a0.imshow(emb[0].reshape(-1, emb.shape[-1]), aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
    a0.set_yticks(range(18), [f"{sc}mm {p}" for sc in SCALES for p in PLANES_9], fontsize=7)
    a0.axvline(767.5, color="k")
    a0.set_xlabel("維度（左 768 = CLS token，右 768 = 1024 個小塊的平均）")
    a0.set_title("原圖 18 張切面各自的 1536 維向量")
    a1 = fig.add_subplot(g[1])
    im = a1.imshow(sim_views, cmap="viridis", vmin=sim_views.min(), vmax=1)
    a1.set_xticks(range(len(names)), ["原圖"] + [f"擴增{k}" for k in range(1, N_AUG + 1)])
    a1.set_yticks(range(len(names)), ["原圖"] + [f"擴增{k}" for k in range(1, N_AUG + 1)])
    for i in range(len(names)):
        for j in range(len(names)):
            a1.text(j, i, f"{sim_views[i, j]:.2f}", ha="center", va="center", color="w", fontsize=9)
    a1.set_title("原圖 vs 擴增：特徵相似度")
    a2 = fig.add_subplot(g[2])
    a2.imshow(sim_planes, cmap="viridis")
    a2.set_yticks(range(18), [f"{sc} {p}" for sc in SCALES for p in PLANES_9], fontsize=6)
    a2.set_xticks([])
    a2.set_title("18 張切面彼此的相似度")
    fig.suptitle(f"08 Curia-2 特徵  {tag}{check}\n訓練時（預設）把 9 個切面平均 → 每個尺度 1536 維 → 2 個尺度串起來 = 3072 維，"
                 f"再交給 LR / MLP 判斷良惡性")
    save(fig, os.path.join(out, "08_embedding.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotation_ids", nargs="*", help="要看哪幾顆（預設：已抽好特徵的前 --max 顆）")
    ap.add_argument("--max", type=int, default=3)
    ap.add_argument("--no-model", action="store_true", help="不跑 Curia-2，只畫 01～06")
    args = ap.parse_args()

    df = pd.read_csv(RAW_CSV, dtype={"PatientID": str, "SeriesInstanceUID": str})
    if args.annotation_ids:
        rows = df[df["AnnotationID"].isin(args.annotation_ids)]
    else:
        done = {f[:-4] for f in os.listdir(FEAT_DIR) if f.endswith(".npz")} if os.path.isdir(FEAT_DIR) else set()
        rows = df[df["SeriesInstanceUID"].isin(done)].head(args.max)
    if rows.empty:
        raise SystemExit("找不到要看的結節")

    os.makedirs(INSPECT_DIR, exist_ok=True)
    bundle = None
    if not args.no_model:
        from process_curia2 import load_curia2
        bundle = load_curia2()
    for _, row in rows.iterrows():
        out = os.path.join(INSPECT_DIR, row["AnnotationID"])
        os.makedirs(out, exist_ok=True)
        print(f"\n{row['AnnotationID']}（label={row['label']}）")
        inspect(row, out, not args.no_model, bundle)
    print(f"\n圖都在 {INSPECT_DIR}")


if __name__ == "__main__":
    main()
