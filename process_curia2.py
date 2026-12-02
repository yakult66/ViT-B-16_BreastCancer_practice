# process.py 的 Curia-2 版本

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from transformers import AutoImageProcessor, AutoModel
from process import augmentation, cube_to_25planes

plt.rcParams['font.family'] = ['Heiti TC']

MODEL_ID = "raidium/curia-2"
PLANES = ("axial", "coronal", "sagittal")


# 視覺化檢查：原始標注 vs 送進模型的三個 HU 切面
def _show_check(img: sitk.Image, real_index: tuple, planes: dict, title: str = "",
                save_path: str | None = None):
    vol = sitk.GetArrayFromImage(img)
    x, y, z = img.TransformPhysicalPointToIndex(real_index)
    c = planes["axial"].shape[0] // 2

    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    ax[0].imshow(vol[z], cmap='gray', vmin=-1350, vmax=150)
    ax[0].plot(x, y, 'r+', markersize=15)
    ax[0].set_title(f'原始標注  Z={z}')
    for a, name in zip(ax[1:], PLANES):
        # 只有「顯示」用肺窗，送進模型的仍是原始 HU
        a.imshow(planes[name], cmap='gray', vmin=-1350, vmax=150)
        a.plot(c, c, 'r+', markersize=15)
        a.set_title(f'HU {name}')
    fig.suptitle(title)

    if save_path:
        fig.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


# 讀檔 + 重採樣到 1mm（同一份 CT 只做一次，可切出多顆結節）
def load_1mm(file_path: str) -> sitk.Image:
    new_spacing = (1.0, 1.0, 1.0)
    img = sitk.ReadImage(file_path)

    # 0. 掃描範圍外的值（-3024 / -2048）統一成 -1024
    img = sitk.Maximum(sitk.Cast(img, sitk.sitkFloat32), -1024.0)

    # 1. 重採樣到 1mm 等向
    new_size = [int(round(osz * ospc / nspc))
                for osz, ospc, nspc in zip(img.GetSize(), img.GetSpacing(), new_spacing)]
    return sitk.Resample(img, new_size, sitk.Transform(), sitk.sitkLinear,
                         img.GetOrigin(), new_spacing, img.GetDirection(),
                         -1024, sitk.sitkFloat32)


# 影像前處理（輸出 HU，不做窗位）
def preImg(file_path: str, real_index: tuple,
           crop_size: int = 96, out_size: int = 64,
           augment: bool = False, rng: np.random.Generator | None = None,
           aug_kwargs: dict | None = None,
           show: bool = False, title: str = "", save_path: str | None = None):
    """
    crop_size : 先切的大小，要比 out_size 大，給擴增旋轉留空間
    out_size  : 最後送進模型的方塊大小
    augment   : True = 用 augmentation() 隨機擴增（只給訓練集）；False = 置中裁切
    aug_kwargs: 傳給 augmentation 的參數，例如 {"noise_std": 30}
    回傳 (hu_cube (out,out,out), planes {axial/coronal/sagittal: (out,out)})
    """
    img_1mm = load_1mm(file_path)
    hu, planes = crop_planes(img_1mm, real_index, crop_size, out_size, augment, rng, aug_kwargs)
    if show or save_path:
        _show_check(img_1mm, real_index, planes, title=title, save_path=save_path)
    return hu, planes


# 從 1mm 影像切出一顆結節的 HU 方塊與三個切面
def crop_planes(img_1mm: sitk.Image, real_index: tuple,
                crop_size: int = 96, out_size: int = 64,
                augment: bool = False, rng: np.random.Generator | None = None,
                aug_kwargs: dict | None = None):
    # 2. 世界座標 (mm) → voxel index (X, Y, Z)
    voxel_idx = np.array(img_1mm.TransformPhysicalPointToIndex(real_index))

    # 3. 補邊後以結節為中心切 crop_size³
    vol = sitk.GetArrayFromImage(img_1mm)
    h = crop_size // 2
    vol = np.pad(vol, pad_width=h, mode='constant', constant_values=-1024)
    vi = voxel_idx + h
    big = vol[vi[2] - h: vi[2] + h, vi[1] - h: vi[1] + h, vi[0] - h: vi[0] + h]
    assert big.shape == (crop_size,) * 3, f"裁切尺寸異常: {big.shape}"

    # 4. 擴增（訓練集）或置中裁切成 out_size³
    if augment:
        hu = augmentation(big, rng=rng, out_size=out_size, **(aug_kwargs or {}))
    else:
        s = (crop_size - out_size) // 2
        hu = big[s:s + out_size, s:s + out_size, s:s + out_size]

    # 5. 取三個正交切面（單通道 HU）
    planes = cube_to_25planes(hu)
    planes = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in planes.items()}
    return hu, planes


# 載入 Curia-2
def load_curia2(device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def _pool(out, pooling: str) -> torch.Tensor:
    """
    Curia-2 是 Dinov2Model（hidden 768、patch 16、輸入 512×512 → 32×32 個 patch）
    pooling:
        "cls"      → pooler_output（經 layernorm 的 CLS token），(B, 768)
        "cls+mean" → CLS 串接所有 patch token 平均（DINOv2 線性評估的做法），(B, 1536)
    """
    cls = out.pooler_output
    if pooling == "cls":
        return cls
    if pooling == "cls+mean":
        return torch.cat([cls, out.last_hidden_state[:, 1:].mean(dim=1)], dim=-1)
    raise ValueError(f"未知的 pooling: {pooling}")


@torch.no_grad()
def extract_features(planes: dict, processor, model, device: str,
                     pooling: str = "cls") -> np.ndarray:
    """三個切面一起送進 Curia-2（一個 batch），串接成一個向量 (3 * dim,)
    processor 會自己做：resize 到 512×512（bicubic）→ 低於 -1000 截掉 → 每張切片各自 z-score
    """
    inputs = processor([planes[n] for n in PLANES], return_tensors="pt").to(device)  # (3, 1, 512, 512)
    return _pool(model(**inputs), pooling).reshape(-1).float().cpu().numpy()


# ===== 特徵擴充：多尺度 × 多切面 =====
# 9 個切面（Setio 2016 的 9-view 做法）：3 個正交面 + 6 個穿過中心的對角面
PLANES_9 = ("axial", "coronal", "sagittal",
            "diag_z1", "diag_z2", "diag_y1", "diag_y2", "diag_x1", "diag_x2")
EMBED_DIM = 1536   # CLS(768) + patch 平均(768)


def cube_to_9planes(cube: np.ndarray) -> list[np.ndarray]:
    """cube (Z, Y, X) 邊長 n → 9 張 (n, n) 切面，順序同 PLANES_9
    對角面沿對角線取樣，間距是 √2 mm（略被壓扁），Curia-2 會再 resize 到 512，影響不大
    """
    n = cube.shape[0]
    c, i = n // 2, np.arange(n)
    j = i[::-1]
    planes = [
        cube[c],                         # axial
        np.flipud(cube[:, c]),           # coronal
        np.flipud(cube[:, :, c]),        # sagittal
        np.flipud(cube[:, i, i]),        # 含 z 軸、沿 xy 對角線
        np.flipud(cube[:, i, j]),        # 含 z 軸、沿 xy 反對角線
        np.flipud(cube[i, :, i]),        # 含 y 軸、沿 zx 對角線
        np.flipud(cube[i, :, j]),
        np.flipud(cube[i, i, :]),        # 含 x 軸、沿 zy 對角線
        np.flipud(cube[i, j, :]),
    ]
    return [np.ascontiguousarray(p, dtype=np.float32) for p in planes]


def denoise_cube(hu: np.ndarray, method: str | None) -> np.ndarray:
    """影像增強（直接在 HU 上做，Curia-2 吃原始 HU，不能用 process.enhancement 的 RGB 窗位版）"""
    if method is None:
        return hu
    img = sitk.GetImageFromArray(hu.astype(np.float32))
    match method:
        case "median":
            img = sitk.Median(img, [1, 1, 1])
        case "bilateral":
            img = sitk.Bilateral(img, domainSigma=1.0, rangeSigma=70.0)
        case "curvature":
            img = sitk.CurvatureFlow(img, timeStep=0.0625, numberOfIterations=3)
        case _:
            raise ValueError(f"未知的 denoise: {method}")
    return sitk.GetArrayFromImage(img)


# ===== 衍生特徵：結節大小、形狀、HU 統計（不靠 Curia-2，直接從 HU 算）=====
DESC_NAMES = (
    # 中心球體內的 HU（不用分割，最穩定）
    "ball3_mean", "ball3_std", "ball5_mean", "ball5_std", "ball5_frac_solid",
    "ball10_mean", "ball10_std", "ball10_frac_solid", "ball10_frac_dense",
    # 分割出來的結節
    "found", "seg_method", "attached_wall",
    "log_volume", "eq_diameter", "feret_diameter", "elongation", "flatness", "roundness",
    "seg_mean", "seg_std", "seg_p90", "seg_frac_solid",
)
SOLID_HU, DENSE_HU = -300.0, -500.0
# 依序嘗試：(門檻, 斷開細連接的半徑)。先切掉血管；太小的結節會被一起切掉，就不切；再找不到就放寬門檻（毛玻璃）
SEG_TRIES = ((-500.0, 1), (-500.0, 0), (-650.0, 0))


def _segment(hu: np.ndarray, r: np.ndarray, thr: float, open_r: int, far: float = 20.0, ball: int = 10):
    """回傳 (結節 mask, 是否貼胸壁 / 縱膈)；找不到回傳 (None, None)
    1. 滾球法：把肺（非實心）做半徑 ball mm 的閉合 → 貼壁的小突起被包進肺裡，厚胸壁留在外面
    2. 實心 ∩ 肺 →（斷開細連接）
    3. 分水嶺：中心最近的實心點、離中心 ≥ far mm 的實心、明顯的空氣 三種種子一起長，
       結節跟血管 / 其他組織在最細的「頸部」分開
    """
    dense = hu > thr
    air = sitk.ConstantPad(sitk.GetImageFromArray((~dense).astype(np.uint8)), [ball] * 3, [ball] * 3, 0)
    lung = sitk.BinaryMorphologicalClosing(air, [ball] * 3)
    lung = sitk.GetArrayFromImage(sitk.Crop(lung, [ball] * 3, [ball] * 3)).astype(bool)
    m = sitk.GetImageFromArray((dense & lung).astype(np.uint8))
    if open_r:
        m = sitk.BinaryMorphologicalOpening(m, [open_r] * 3)
    M = sitk.GetArrayFromImage(m).astype(bool)
    near = M & (r <= 5)
    if not near.any():
        return None, None
    seed = tuple(np.argwhere(near)[np.argmin(r[near])])

    dist = sitk.SmoothingRecursiveGaussian(
        sitk.SignedMaurerDistanceMap(m, insideIsPositive=False, squaredDistance=False), 1.0)
    E = sitk.GetArrayFromImage(dist)
    mk = np.zeros(hu.shape, np.uint8)
    mk[M & (r >= far)] = 2
    mk[(~M) & (E > 1.5)] = 3
    mk[seed] = 1
    W = sitk.GetArrayFromImage(sitk.MorphologicalWatershedFromMarkers(
        dist, sitk.GetImageFromArray(mk), markWatershedLine=False, fullyConnected=True))
    lab = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(((W == 1) & M).astype(np.uint8))))
    nod = lab == lab[seed]
    if not nod.any():
        return None, None
    grown = sitk.GetArrayFromImage(sitk.BinaryDilate(sitk.GetImageFromArray(nod.astype(np.uint8)), [2] * 3))
    attached = bool((dense & ~lung & grown.astype(bool)).any())
    return nod, attached


def nodule_descriptors(hu: np.ndarray, return_mask: bool = False):
    """hu：以結節為中心、1mm 的 HU 方塊（原圖，不擴增，例如 64³）→ len(DESC_NAMES) 維向量"""
    c = hu.shape[0] // 2
    zz, yy, xx = np.indices(hu.shape)
    r = np.sqrt((zz - c) ** 2 + (yy - c) ** 2 + (xx - c) ** 2)

    d = {}
    for rad in (3, 5, 10):
        v = hu[r <= rad]
        d[f"ball{rad}_mean"], d[f"ball{rad}_std"] = v.mean(), v.std()
        d[f"ball{rad}_frac_solid"] = (v > SOLID_HU).mean()
        d[f"ball{rad}_frac_dense"] = (v > DENSE_HU).mean()

    comp, method, attached = None, len(SEG_TRIES), False
    for method, (thr, open_r) in enumerate(SEG_TRIES):
        comp, attached = _segment(hu, r, thr, open_r)
        if comp is not None:
            break

    if comp is None:
        d.update({k: 0.0 for k in DESC_NAMES if k not in d})
        d["seg_method"] = float(len(SEG_TRIES))
    else:
        st = sitk.LabelShapeStatisticsImageFilter()
        st.ComputeFeretDiameterOn()
        st.Execute(sitk.GetImageFromArray(comp.astype(np.uint8)))
        v = hu[comp]
        d.update({
            "found": 1.0, "seg_method": float(method), "attached_wall": float(attached),
            "log_volume": np.log1p(st.GetPhysicalSize(1)),
            "eq_diameter": 2 * st.GetEquivalentSphericalRadius(1),
            "feret_diameter": st.GetFeretDiameter(1),
            "elongation": st.GetElongation(1), "flatness": st.GetFlatness(1), "roundness": st.GetRoundness(1),
            "seg_mean": v.mean(), "seg_std": v.std(), "seg_p90": np.percentile(v, 90),
            "seg_frac_solid": (v > SOLID_HU).mean(),
        })
    vec = np.nan_to_num(np.array([d[k] for k in DESC_NAMES], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (vec, comp) if return_mask else vec


def multiscale_views(img_1mm: sitk.Image, real_index: tuple, scales=(32, 64),
                     n_aug: int = 0, rng: np.random.Generator | None = None,
                     denoise: str | None = None, return_cube: bool = False):
    """一顆結節 → [原始, 擴增1, ..., 擴增n]，每個 view 是 len(scales) × 9 張切面（尺度在外、切面在內）
    先切 max(scales)³ 的方塊（擴增時在這一步做旋轉 / 翻轉 / 位移 / 雜訊），小尺度從同一個方塊正中間再切
    """
    big = max(scales)
    views, base = [], None
    for k in range(n_aug + 1):
        hu, _ = crop_planes(img_1mm, real_index, crop_size=int(big * 1.5), out_size=big,
                            augment=k > 0, rng=rng)
        if k == 0:
            base = hu               # 原圖（去雜訊前），給 nodule_descriptors 用
        hu = denoise_cube(hu, denoise)
        imgs = []
        for s in scales:
            o = (big - s) // 2
            imgs += cube_to_9planes(hu[o:o + s, o:o + s, o:o + s])
        views.append(imgs)
    return (views, base) if return_cube else views


@torch.no_grad()
def embed_images(images: list[np.ndarray], processor, model, device: str,
                 batch_size: int = 18) -> np.ndarray:
    """一串 HU 切面 → (N, 1536)：CLS(768) 串接 patch token 平均(768)
    兩種 pooling 都存，訓練時再選要用 cls 還是 cls+mean
    """
    out = []
    for k in range(0, len(images), batch_size):
        inputs = processor(images[k:k + batch_size], return_tensors="pt").to(device)
        o = model(**inputs)
        out.append(torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(dim=1)], dim=-1)
                   .float().cpu().numpy())
    return np.concatenate(out)


# main：抽特徵存成 npz，之後拿去訓練分類器
if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(base_dir, 'test', 'mini_luna25_10.csv'))
    dataset_dir = os.path.join(base_dir, 'test', 'mini_images_10')
    df['file_path'] = [os.path.join(dataset_dir, f"{uid}.mha") for uid in df['SeriesInstanceUID']]

    check_dir = os.path.join(base_dir, 'test', 'check_curia2')  # None = 不輸出對照圖
    if check_dir:
        os.makedirs(check_dir, exist_ok=True)

    processor, model, device = load_curia2()
    print(f"Curia-2 已載入（{device}）")

    feats = []
    for _, row in df.iterrows():
        _, planes = preImg(
            row['file_path'],
            (float(row['CoordX']), float(row['CoordY']), float(row['CoordZ'])),
            title=f"{row['AnnotationID']}  label={row['label']}",
            save_path=os.path.join(check_dir, f"{row['AnnotationID']}.png") if check_dir else None,
        )
        feats.append(extract_features(planes, processor, model, device))

    out_path = os.path.join(base_dir, 'test', 'curia2_features.npz')
    np.savez(out_path,
             features=np.stack(feats),
             labels=df['label'].to_numpy(),
             annotation_ids=df['AnnotationID'].to_numpy())
    print(f"特徵 {np.stack(feats).shape} 已存到 {out_path}")
