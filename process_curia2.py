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
