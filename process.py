import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = ['Heiti TC']   

# 結節對比度調整
def window(cube: np.ndarray, wl: float, ww: float) -> np.ndarray:
    hu_min = wl - (ww / 2.0)
    hu_max = wl + (ww / 2.0)
    clipped = np.clip(cube, hu_min, hu_max)
    return ((clipped - hu_min) / (hu_max - hu_min)).astype(np.float32)

# 將3D轉換為2.5D
def cube_to_25planes(cube: np.ndarray) -> dict:
    c = cube.shape[0] // 2
    return {
        "axial":    cube[c],                   # (64, 64, 3)
        "coronal":  np.flipud(cube[:, c]),     # (64, 64, 3)
        "sagittal": np.flipud(cube[:, :, c]),  # (64, 64, 3)
    }

# 視覺化檢查影像前處理跟原始結節位置
def _show_check(img: sitk.Image, real_index: tuple, cube_25D: dict, title: str = "",
                channel: int = 0, save_path: str | None = None):
    """
    img        : preImg 已讀入的原始影像（未重採樣）
    real_index : 結節世界座標 (mm)
    cube_25D   : cube_to_25planes 的結果
    channel    : 0=肺窗, 1=縱膈窗, 2=骨窗
    save_path  : 有給就存成圖檔、不跳視窗；None 則跳出視窗顯示
    """
    vol = sitk.GetArrayFromImage(img)            
    x, y, z = img.TransformPhysicalPointToIndex(real_index)
    # 結節中心點
    c = cube_25D["axial"].shape[0] // 2

    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    ax[0].imshow(vol[z], cmap='gray', vmin=-1350, vmax=150)
    ax[0].plot(x, y, 'r+', markersize=15)
    ax[0].set_title(f'原始標注  Z={z}')
    for a, name in zip(ax[1:], ['axial', 'coronal', 'sagittal']):
        a.imshow(cube_25D[name][..., channel], cmap='gray')
        a.plot(c, c, 'r+', markersize=15)
        a.set_title(f'pre_img {name}')
    fig.suptitle(title)

    if save_path:
        fig.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close(fig)          # 存完就關掉，避免大量圖累積在記憶體
    else:
        plt.show()

# 影像前處理
def preImg(file_path: str, real_index: tuple, show: bool = False, title: str = "",
           save_path: str | None = None, enhance: dict | None = None):
    """檢查用（擇一）：
    show=True       → 跳出視窗顯示原始標注與切出結果的對照圖
    save_path="..." → 把對照圖存成圖檔（不跳視窗）
    enhance         : 傳給 data_enhancement 的參數，例如 {"denoise": "median"}；None = 不增強
    """
    new_spacing = (1.0, 1.0, 1.0)
    img = sitk.ReadImage(file_path)
    ori_size = img.GetSize()
    ori_spacing = img.GetSpacing()

    # 1. Spatial Resampling (1mm isotropic)
    new_size = [
        int(round(osz * ospc / nspc))
        for osz, ospc, nspc in zip(ori_size, ori_spacing, new_spacing)
    ]
    img_1mm = sitk.Resample(
        img,
        new_size,
        sitk.Transform(),
        sitk.sitkLinear,
        img.GetOrigin(),
        new_spacing,
        img.GetDirection(),
        -1000,
        img.GetPixelID()
    )

    # 2. World coordinates (mm) -> Voxel index (X, Y, Z)
    voxel_idx = img_1mm.TransformPhysicalPointToIndex(real_index)

    # 3. Pad & Crop to 64x64x64
    img_to_num = sitk.GetArrayFromImage(img_1mm)
    half_width = 64 // 2

    fill_null_pixel = np.pad(
        img_to_num,  
        pad_width=half_width, 
        mode='constant', 
        constant_values=-1000
    )

    voxel_idx = np.array(voxel_idx) + half_width
    lung_nodule = fill_null_pixel[
        voxel_idx[2] - half_width : voxel_idx[2] + half_width,  
        voxel_idx[1] - half_width : voxel_idx[1] + half_width,  
        voxel_idx[0] - half_width : voxel_idx[0] + half_width   
    ]

    # 防呆檢查：確保裁切結果嚴格為 (64, 64, 64)
    assert lung_nodule.shape == (64, 64, 64), f"裁切尺寸異常: {lung_nodule.shape}"

    # 4. 影像增強 + 多窗位合成 3D RGB Cube（enhance=None 時,only Multi-windowing & Compose 3D RGB Cube）
    cube = enhancement(lung_nodule, **(enhance or {}))  # (64, 64, 64, 3)

    # 5. Extract 2.5D Orthogonal Planes
    cube_25D = cube_to_25planes(cube)

    # 6. （選用）視覺化檢查影像前處理跟原始結節位置
    if show or save_path:
        _show_check(img, real_index, cube_25D, title=title, save_path=save_path)

    return cube, cube_25D

# 影像擴增（20261123還沒看完）
def augmentation(hu_cube: np.ndarray,
                 rng: np.random.Generator | None = None,
                 out_size: int = 64,
                 flip: bool = True,
                 rotate_deg: float = 180.0,
                 tilt_deg: float = 0.0,
                 shift_mm: float = 2.0,
                 scale: float = 0.0,
                 hu_shift: float = 20.0,
                 noise_std: float = 20.0,
                 record: dict | None = None) -> np.ndarray:
    """只給訓練集用，若都設 0 / False ->沒做擴增。
    hu_cube    : HU 方塊 (Z, Y, X)，建議比 out_size 大（例如 96），轉完四角才不會補到空氣
    rng        : 亂數產生器，給固定 seed 可以重現結果；None = 每次都不同
    out_size   : 輸出大小，從中間取 out_size³
    flip       : x / y / z 各 50% 機率鏡像
    rotate_deg : 在 axial 平面隨機轉 ±rotate_deg 度（180 = 任意角度）
    tilt_deg   : 前後、左右隨機傾斜 ±tilt_deg 度，讓 axial 也切到新內容；z 方向較模糊，建議 ≤ 15，0 = 不傾斜
    shift_mm   : 中心隨機偏移 ±shift_mm（模擬標註點不在正中心）
    scale      : 隨機放大縮小 ±scale（0.1 = ±10%）；大小是惡性的重要線索，預設不做
    hu_shift   : 整體 HU 隨機加減 ±hu_shift（模擬不同機器）
    noise_std  : 加上標準差 noise_std HU 的雜訊
    record     : 給一個 dict 就把每一步的中間結果和抽到的數值記進去（檢查用，不影響結果）
    """
    rng = rng or np.random.default_rng()

    # 1. 翻轉：機率<50%,{axix=>0(頭腳翻轉),＝>1(前胸後背翻轉),=>2(左右翻轉)}
    flipped = []
    if flip:
        for axis in (0, 1, 2):                           
            if rng.random() < 0.5:
                hu_cube = np.flip(hu_cube, axis)
                flipped.append(axis)

    img = sitk.GetImageFromArray(hu_cube.astype(np.float32))
    center = [(n - 1) / 2.0 for n in img.GetSize()]

    # 2. (旋轉 + 位移=>rotate) + 縮放(zoom)：放在同一個轉換裡
    angle_x = np.deg2rad(rng.uniform(-tilt_deg, tilt_deg))       # 繞 x 軸 = 前後傾斜
    angle_y = np.deg2rad(rng.uniform(-tilt_deg, tilt_deg))       # 繞 y 軸 = 左右傾斜
    angle_z = np.deg2rad(rng.uniform(-rotate_deg, rotate_deg))   # 繞 z 軸 = 在 axial 平面轉

    rotate = sitk.Euler3DTransform()
    rotate.SetCenter(center)
    rotate.SetRotation(angle_x, angle_y, angle_z)
    translation = rng.uniform(-shift_mm, shift_mm, 3)
    rotate.SetTranslation(translation.tolist())

    s = rng.uniform(1 - scale, 1 + scale)
    zoom = sitk.ScaleTransform(3, [s, s, s])
    zoom.SetCenter(center)

    tf = sitk.CompositeTransform([rotate, zoom])          

    # 以方塊中心為準，取出 out_size³；超出原方塊的地方補空氣 -1000
    origin = [c - (out_size - 1) / 2.0 for c in center]
    img = sitk.Resample(img, [out_size] * 3, tf, sitk.sitkLinear,
                        origin, (1.0, 1.0, 1.0), img.GetDirection(), -1000, sitk.sitkFloat32)
    hu = sitk.GetArrayFromImage(img) # 轉回(Z, Y, X)

    # 3. 強度：整體 HU 加減 + 雜訊
    geom = hu
    shift_value = rng.uniform(-hu_shift, hu_shift)
    hu = hu + shift_value
    noise = rng.normal(0, noise_std, hu.shape)
    if record is not None:
        record.update(flip_axes=flipped, flipped_cube=hu_cube.copy(), geom=geom.copy(),
                      angles_deg=np.rad2deg([angle_x, angle_y, angle_z]), translation_mm=translation,
                      scale=s, hu_shift=shift_value, after_shift=hu.copy(), noise=noise)
    hu = hu + noise
    return hu.astype(np.float32)


# 影像增強
def enhancement(hu_cube: np.ndarray,
                     denoise: str | None = None,
                     z_blur: float = 0.0,
                     third_channel: str = "bone") -> np.ndarray:
    """
    denoise（去雜訊）:
        None        → 不做
        "median"    → 取周圍的中間值，雜訊去最乾淨，但細血管、毛刺會不見
        "bilateral" → 只跟 HU 相近的鄰居平均，細血管和邊界都留得住，但去雜訊較弱
        "curvature" → 像砂紙磨掉小顆粒，效果介於上面兩個之間
    z_blur（上下方向模糊，0 = 不做）:
        只會讓 z 更模糊；實測 2.0mm / 2.5mm 本來就差不多，建議維持 0（不做）
    third_channel（第三層 B 放什麼，和切面方向無關）:
        "bone"        → 骨窗，幾乎全黑（原本的做法）
        "narrow_lung" → 窄肺窗，讓肺裡淡淡的東西更明顯
        "blob"        → 圓圓一顆的地方會亮（找結節）
        "vessel"      → 長條形的地方會亮（找血管）
    """
    img = sitk.GetImageFromArray(hu_cube.astype(np.float32))

    # 1. 去雜訊
    match denoise:
        case None:
            pass
        case "median":
            img = sitk.Median(img, [1, 1, 1]) 
        case "bilateral":
            img = sitk.Bilateral(img, domainSigma=1.0, rangeSigma=70.0)
        case "curvature":
            img = sitk.CurvatureFlow(img, timeStep=0.0625, numberOfIterations=3)
        case _:
            raise ValueError(f"未知的 denoise: {denoise}")

    # 2. 針對z軸採取高斯模糊
    """
    1e-3＝0.001近似0，在模糊處理上近似0效果
    """
    if z_blur > 0:
        img = sitk.SmoothingRecursiveGaussian(img, sigma=[1e-3, 1e-3, z_blur])

    hu = sitk.GetArrayFromImage(img)                      # (Z, Y, X)

     # 3. 轉成 R/G/B 三層
    lung        = window(hu, wl=-600, ww=1500)            # R: 肺窗
    mediastinal = window(hu, wl=40,   ww=400)             # G: 縱膈窗
    match third_channel:
        case "bone":
            third = window(hu, wl=300, ww=1500)               # B: 骨窗
        case "narrow_lung":
            third = window(hu, wl=-700, ww=600)               # B: 窄肺窗
        case "blob" | "vessel":
            third = _hessian_objectness(img, blob=(third_channel == "blob"))
        case _:
            raise ValueError(f"未知的 third_channel: {third_channel}")

    return np.stack([lung, mediastinal, third], axis=-1)  # (64, 64, 64, 3)


# 資料擴增

def _hessian_objectness(img: sitk.Image, blob: bool, sigmas=(1.0, 2.0, 3.0)) -> np.ndarray:
    """找出圓形（blob=True）或長條形（blob=False）的結構，越像就越亮。"""
    responses = []
    for s in sigmas:                                       # 每個 sigma 找一種大小
        smoothed = sitk.SmoothingRecursiveGaussian(img, sigma=s)
        r = sitk.ObjectnessMeasure(
            smoothed,
            objectDimension=0 if blob else 1,   # 0 = 找圓形，1 = 找長條
            brightObject=True,                   # 找比周圍亮的東西
        )
        responses.append(sitk.GetArrayFromImage(r) * s ** 2)  # 讓大小不同的結構可以比較
    out = np.max(responses, axis=0)
    # 縮放到 0~1，避免結節太亮把其他結構壓成全黑
    top = np.percentile(out, 99.5)
    return (np.clip(out / top, 0, 1) if top > 0 else out).astype(np.float32)


# main
if __name__ == "__main__":
    # 以這個檔案所在的資料夾為基準，從哪裡執行都找得到
    base_dir = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(base_dir, 'test', 'mini_luna25_10.csv'))
    dataset_dir = os.path.join(base_dir, 'test', 'mini_images_10') + '/'
    df['file_path'] = dataset_dir + df['SeriesInstanceUID'].astype(str) + '.mha'

    # 結節檢查對照圖資料夾；設成 None 就不輸出
    check_dir = os.path.join(base_dir, 'test', 'check')
    if check_dir:
        os.makedirs(check_dir, exist_ok=True)

    pre_img = df.apply(
        lambda row: preImg(
            str(row['file_path']),
            (float(row['CoordX']), float(row['CoordY']), float(row['CoordZ'])),
            title=f"{row['AnnotationID']}  label={row['label']}",
            save_path=os.path.join(check_dir, f"{row['AnnotationID']}.png") if check_dir else None,
        ),
        axis=1
    )
    if check_dir:
        print(f"視覺化檢查影像前處理跟原始結節位置已輸出到 {check_dir}（共 {len(df)} 張）")