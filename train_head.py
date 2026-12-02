"""Curia-2 遷移學習：骨幹凍結，只訓練特徵後面的分類頭，評估良性 / 惡性

讀 stream_curia2.py 產生的多尺度 / 多切面特徵，可選：
- 特徵擴充    --scales / --planes / --pooling / --plane-agg 決定用哪些尺度、切面、怎麼組合
- 影像擴增    --use-aug：把擴增影像的特徵加進練習題；--tta：考試時把原圖和擴增版本的預測平均
- 特徵空間擴增 --feat-aug smote / gauss / mixup：在 embedding 上產生更多惡性樣本（只加在練習題）
- 分類頭      --head lr（logistic regression，L2）/ mlp（一層隱藏層）
              少量但有用的特徵（對抗「特徵比樣本多」的過擬合）：
                --head l1     L1 logistic regression，自動把大部分維度的權重壓成 0
                --head lda    收縮式 LDA（特徵比樣本多時的經典做法）
                --head proto  原型相似度：跟「惡性平均」「良性平均」各有多像 → 2 個數字
                --head stack  分組堆疊：32 mm、64 mm、衍生特徵各訓練一個小模型，再合併 3 個機率
              --stable 0.25   只留對擴增最穩定的 25% Curia-2 維度（換角度就亂跳的維度是雜訊）
- 衍生特徵    --extra size hu growth（或 all）：只用影像算出來的——結節大小形狀、HU 統計、跟上次掃描比的成長
              --no-curia：只用衍生特徵（看 Curia-2 到底多貢獻了多少）
- 特徵工程    （都不看答案，不會洩漏；只用影像，不用年齡性別等臨床資料）
              --norm l2 / sqrt / sqrt+l2      切面合併前先調整 Curia-2 數值
              --plane-agg mean+std            切面平均再加切面之間的標準差（不規則的結節換角度看差比較多）
              --consistency                   一致性分數：切面之間、32 vs 64 mm 的相似度 → 每顆結節多 5 個數字
              --aug-mean                      原圖和擴增版本的特徵先平均成一份（比較穩、雜訊比較少）

評估方式
- 依「病人」分組做 5 折交叉驗證：同一個病人的結節只會在練習題或考試題其中一邊
- 每一折在練習題內部再分 3 組，挑超參數、也挑判斷門檻（考試題完全不參與）
- 指標：AUC、PR-AUC、敏感度、特異度、PPV、NPV、F1、準確率，以病人為單位 bootstrap 算 95% 信賴區間
- 結果存在 results/<名稱>/，並在 results/summary.csv 加一列，方便比較不同設定

用法
    python train_head.py                                   # 預設：LR、32+64 mm、9 切面平均、cls+mean
    python train_head.py --use-aug --tta                   # 加影像擴增
    python train_head.py --use-aug --feat-aug smote        # 再加特徵空間擴增
    python train_head.py --head mlp --feat-aug mixup
    python train_head.py --threshold sens --target-sens 0.9   # 門檻改成「敏感度至少 0.9」
    python train_head.py --extra all                       # Curia-2 + 全部衍生特徵
    python train_head.py --extra all --no-curia            # 只用衍生特徵
    python train_head.py --norm sqrt+l2 --aug-mean         # 數值調整 + 擴增平均
    python train_head.py --plane-agg mean+std --consistency
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.family"] = ["Heiti TC"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NPZ = os.path.join(BASE_DIR, "data", "curia2_full", "curia2_features_all.npz")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RAW_CSV = os.path.join(BASE_DIR, "data", "LUNA25_Public_Training_Development_Data.csv")
EXTRA_GROUPS = {
    "size": ["found", "seg_method", "attached_wall", "log_volume", "eq_diameter", "feret_diameter",
             "elongation", "flatness", "roundness"],
    "hu": ["ball3_mean", "ball3_std", "ball5_mean", "ball5_std", "ball5_frac_solid", "ball10_mean",
           "ball10_std", "ball10_frac_solid", "ball10_frac_dense", "seg_mean", "seg_std", "seg_p90",
           "seg_frac_solid"],
}


# ===== 1. 讀特徵、選尺度 / 切面 / pooling =====
def _chunked(fn, A: np.ndarray, bs: int = 256) -> np.ndarray:
    """沿第 0 軸分批處理，避免整個擴增特徵一次轉成 float32 吃光記憶體"""
    return np.concatenate([fn(A[k:k + bs]) for k in range(0, len(A), bs)])


def _normalize(A: np.ndarray, norm: str) -> np.ndarray:
    """數值調整，每個切面的 CLS、patch 平均各自做（兩者數值大小不同）
    sqrt：sign(x)·√|x|，把特別大的值壓小，避免少數幾維主導
    l2  ：每個向量縮放成長度 1，只留「方向」（基礎模型特徵常用）"""
    if norm == "none":
        return A
    A = A.astype(np.float32)
    parts = [A[..., :768], A[..., 768:]] if A.shape[-1] == 1536 else [A]
    out = []
    for P in parts:
        if "sqrt" in norm:
            P = np.sign(P) * np.sqrt(np.abs(P))
        if "l2" in norm:
            P = P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-8)
        out.append(P)
    return np.concatenate(out, axis=-1)


def _pick(A: np.ndarray, s_idx, n_planes: int, pooling: str, norm: str) -> np.ndarray:
    """A (..., 尺度, 切面, 1536) → (..., 選到的尺度, 選到的切面, 768 或 1536)"""
    A = A[..., s_idx, :n_planes, :]
    if pooling == "cls":
        A = A[..., :768]
    return _normalize(A, norm)


def _select(A: np.ndarray, s_idx, n_planes: int, pooling: str, plane_agg: str, norm: str = "none") -> np.ndarray:
    """A (..., 尺度, 切面, 1536) → (..., 維度)"""
    A = _pick(A, s_idx, n_planes, pooling, norm)
    if plane_agg in ("mean", "mean+std"):   # 9 個切面平均：維度小、對方向不敏感
        M = A.mean(axis=-2, dtype=np.float32)
        if plane_agg == "mean+std":         # 再加切面之間的標準差：不規則的結節換角度看差比較多
            M = np.concatenate([M, A.std(axis=-2, dtype=np.float32)], axis=-1)
        return M.reshape(M.shape[:-2] + (-1,))
    A = A.astype(np.float32)           # concat：每個切面各自保留，維度 × 切面數
    return A.reshape(A.shape[:-3] + (-1,))


def _consistency(A: np.ndarray, s_idx, n_planes: int, pooling: str, norm: str) -> np.ndarray:
    """一致性分數：幾千維 → 每顆結節幾個數字（cosine 相似度，1 = 完全一樣）
    每個尺度：9 個切面兩兩相似度的平均、最小值（形狀越不規則，換角度看差越多）
    每兩個尺度：切面平均向量之間的相似度（結節跟周圍環境像不像）"""
    A = _pick(A, s_idx, n_planes, pooling, norm).astype(np.float32)
    U = A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-8)
    G = np.einsum("...pd,...qd->...pq", U, U)                    # (..., 尺度, 切面, 切面)
    iu = np.triu_indices(U.shape[-2], 1)
    off = G[..., iu[0], iu[1]]                                    # (..., 尺度, 切面對數)
    cols = [off.mean(-1), off.min(-1)]                            # 各 (..., 尺度)
    M = U.mean(-2)
    M = M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-8)    # (..., 尺度, D)
    n_s = M.shape[-2]
    cross = [(M[..., i, :] * M[..., j, :]).sum(-1, keepdims=True) for i in range(n_s) for j in range(i + 1, n_s)]
    return np.concatenate(cols + cross, axis=-1).astype(np.float32)


def consistency_names(scales) -> list[str]:
    s = list(scales)
    return ([f"cons_mean_{x}mm" for x in s] + [f"cons_min_{x}mm" for x in s]
            + [f"cons_{a}vs{b}mm" for i, a in enumerate(s) for b in s[i + 1:]])


def load(npz_path: str, scales=None, planes="all", pooling="cls+mean", plane_agg="mean",
         norm="none", consistency=False):
    """回傳 X, aug, y, groups, ann, cons；cons = (原圖的一致性分數, 擴增版本的一致性分數, 名稱) 或 None"""
    d = np.load(npz_path, allow_pickle=True)
    if d["features"].ndim == 2:
        # 舊格式（試跑時的 data/curia2_stream）：已經是一顆結節一個向量，尺度 / 切面 / pooling 選項無效
        if norm != "none" or consistency or plane_agg == "mean+std":
            raise SystemExit("舊格式特徵檔沒有切面資訊，不能用 --norm / --consistency / --plane-agg mean+std")
        print("舊格式特徵檔：3 個正交切面、單一尺度、CLS，--scales / --planes / --pooling / --plane-agg 不適用")
        ann = d["annotation_ids"].astype(str)
        groups = (d["patient_ids"].astype(str) if "patient_ids" in d.files
                  else np.array([a.split("_")[0] for a in ann]))
        aug = d["aug_features"].astype(np.float32) if "aug_features" in d.files else None
        return d["features"].astype(np.float32), aug, d["labels"].astype(int), groups, ann, None
    if d["features"].ndim != 4:
        raise SystemExit(f"看不懂的特徵格式：features 形狀 {d['features'].shape}")
    all_scales = [int(s) for s in d["scales"]]
    scales = scales or all_scales
    missing = set(scales) - set(all_scales)
    if missing:
        raise SystemExit(f"特徵檔裡沒有尺度 {sorted(missing)}，只有 {all_scales}")
    s_idx = [all_scales.index(s) for s in scales]
    n_planes = 3 if planes == "ortho" else 9

    has_aug = "aug_features" in d.files
    F = d["features"]
    Fa = d["aug_features"] if has_aug else None
    X = _chunked(lambda a: _select(a, s_idx, n_planes, pooling, plane_agg, norm), F)
    aug = _chunked(lambda a: _select(a, s_idx, n_planes, pooling, plane_agg, norm), Fa) if has_aug else None
    cons = None
    if consistency:
        C = _chunked(lambda a: _consistency(a, s_idx, n_planes, pooling, norm), F)
        Ca = _chunked(lambda a: _consistency(a, s_idx, n_planes, pooling, norm), Fa) if has_aug else None
        cons = (C, Ca, consistency_names(scales))
    return (X, aug, d["labels"].astype(int), d["patient_ids"].astype(str), d["annotation_ids"].astype(str), cons)


def load_extra(npz_path: str, ann: np.ndarray, groups: list[str]) -> tuple[np.ndarray, list[str]]:
    """衍生特徵 (結節數, k)，順序跟 ann 一樣
    size / hu：stream_curia2.py 從影像算好的（descriptors）
    growth：同一顆結節（NoduleID）跟「上一次」掃描比：有沒有前一次、隔幾年、直徑 / 體積變多少、每年變多少
            只看過去、不看未來；同一個病人一定在同一折，不會洩漏答案
    """
    groups = ["size", "hu", "growth"] if "all" in groups else groups
    cols, names = [], []
    df = pd.read_csv(RAW_CSV, dtype={"PatientID": str}).set_index("AnnotationID").loc[ann]

    d = np.load(npz_path, allow_pickle=True)
    if any(g in groups for g in ("size", "hu", "growth")) and "descriptors" not in d.files:
        raise SystemExit("特徵檔裡沒有 descriptors，請用新版 stream_curia2.py 重抽")
    desc = d["descriptors"].astype(np.float32) if "descriptors" in d.files else None
    dn = [str(x) for x in d["desc_names"]] if desc is not None else []
    for g in ("size", "hu"):
        if g in groups:
            for k in EXTRA_GROUPS[g]:
                cols.append(desc[:, dn.index(k)])
                names.append(k)

    if "growth" in groups:
        diam, logv = desc[:, dn.index("eq_diameter")], desc[:, dn.index("log_volume")]
        date = pd.to_datetime(df["StudyDate"].astype(str), format="%Y%m%d").to_numpy()
        nid = df["NoduleID"].to_numpy()
        g = np.zeros((len(ann), 6), np.float32)
        for nod in np.unique(nid):
            idx = np.where(nid == nod)[0]
            idx = idx[np.argsort(date[idx])]
            for prev, cur in zip(idx[:-1], idx[1:]):
                yrs = max((date[cur] - date[prev]) / np.timedelta64(1, "D") / 365.25, 0.1)
                dd, dv = diam[cur] - diam[prev], logv[cur] - logv[prev]
                g[cur] = [1, yrs, dd, dv, dd / yrs, dv / yrs]
        cols += list(g.T)
        names += ["has_prior", "years_since_prior", "diam_change", "logvol_change",
                  "diam_change_per_year", "logvol_change_per_year"]
    return np.stack(cols, axis=1).astype(np.float32), names


# ===== 2. 特徵空間擴增 + 分類頭 =====
def smote(X, y, ratio, k, rng):
    """惡性樣本補到 良性數 × ratio：隨機挑一顆惡性，往它的 k 個惡性鄰居之間隨機取一點"""
    Xm = X[y == 1]
    n_new = int(ratio * (y == 0).sum()) - len(Xm)
    if n_new <= 0 or len(Xm) < 2:
        return X, y
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(Xm))).fit(Xm)
    neigh = nn.kneighbors(Xm, return_distance=False)[:, 1:]
    i = rng.integers(0, len(Xm), n_new)
    j = neigh[i, rng.integers(0, neigh.shape[1], n_new)]
    lam = rng.random((n_new, 1))
    new = Xm[i] + lam * (Xm[j] - Xm[i])
    return np.concatenate([X, new]), np.concatenate([y, np.ones(n_new, dtype=y.dtype)])


def gauss_oversample(X, y, ratio, sigma, rng):
    """惡性樣本補到 良性數 × ratio：複製惡性樣本再加高斯雜訊（特徵已標準化，sigma 以標準差為單位）"""
    Xm = X[y == 1]
    n_new = int(ratio * (y == 0).sum()) - len(Xm)
    if n_new <= 0:
        return X, y
    new = Xm[rng.integers(0, len(Xm), n_new)] + rng.normal(0, sigma, (n_new, X.shape[1]))
    return np.concatenate([X, new]), np.concatenate([y, np.ones(n_new, dtype=y.dtype)])


class FeatureAug(ClassifierMixin, BaseEstimator):
    """fit 時先在特徵空間擴增再交給分類頭；predict 不擴增。
    包成 estimator 放在 pipeline 裡，內層交叉驗證的驗證題就不會混到由它產生的假樣本"""

    def __init__(self, estimator=None, method="none", ratio=1.0, k=5, sigma=0.1, seed=0):
        self.estimator = estimator
        self.method = method
        self.ratio = ratio
        self.k = k
        self.sigma = sigma
        self.seed = seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        if self.method == "smote":
            X, y = smote(X, y, self.ratio, self.k, rng)
        elif self.method == "gauss":
            X, y = gauss_oversample(X, y, self.ratio, self.sigma, rng)
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


class TorchMLP(ClassifierMixin, BaseEstimator):
    """一層隱藏層的 MLP；mixup_alpha > 0 時做 mixup（兩筆特徵、標籤按比例混合）"""

    def __init__(self, hidden=256, dropout=0.3, weight_decay=1e-2, lr=1e-3, epochs=60,
                 batch_size=128, mixup_alpha=0.0, seed=0):
        self.hidden = hidden
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.mixup_alpha = mixup_alpha
        self.seed = seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = torch.as_tensor(X, dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.float32)
        pos = float(y.sum())
        pos_weight = torch.tensor((len(y) - pos) / max(pos, 1.0))
        self.net_ = torch.nn.Sequential(
            torch.nn.Linear(X.shape[1], self.hidden), torch.nn.GELU(),
            torch.nn.Dropout(self.dropout), torch.nn.Linear(self.hidden, 1))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.net_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(y))
            for b in range(0, len(y), self.batch_size):
                idx = perm[b:b + self.batch_size]
                xb, yb = X[idx], y[idx]
                if self.mixup_alpha > 0:
                    lam = float(rng.beta(self.mixup_alpha, self.mixup_alpha))
                    p = torch.randperm(len(idx))
                    xb, yb = lam * xb + (1 - lam) * xb[p], lam * yb + (1 - lam) * yb[p]
                opt.zero_grad()
                loss_fn(self.net_(xb).squeeze(1), yb).backward()
                opt.step()
        self.net_.eval()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            p = torch.sigmoid(self.net_(torch.as_tensor(X, dtype=torch.float32)).squeeze(1)).numpy()
        return np.stack([1 - p, p], axis=1)


class ExtraWeight(TransformerMixin, BaseEstimator):
    """標準化後把最後 n_extra 欄（衍生特徵）乘上 weight
    3072 維 Curia-2 跟 30 個衍生特徵共用同一個正則化強度時，少數強特徵（例如結節大小）會被一起壓扁；
    乘上 weight 等於讓它們的懲罰變成 1 / weight²，weight 由內層交叉驗證挑"""

    def __init__(self, n_extra=0, weight=1.0):
        self.n_extra = n_extra
        self.weight = weight

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not self.n_extra or self.weight == 1.0:
            return X
        X = np.array(X, dtype=np.float32, copy=True)
        X[:, -self.n_extra:] *= self.weight
        return X


class ShrinkLDA(ClassifierMixin, BaseEstimator):
    """收縮式 LDA：找一個「最能分開良惡性」的方向 w = Σ⁻¹(μ惡 − μ良)
    特徵比樣本多時 Σ 算不準，所以往單位矩陣收縮：Σ = (1−a)·S + a·ν·I（a = "auto" 用 Ledoit-Wolf 估）
    用 Woodbury 公式只解「樣本數 × 樣本數」的方程式，3072 維也很快；投影後的分數再用 LR 轉成機率"""

    def __init__(self, shrinkage="auto"):
        self.shrinkage = shrinkage

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        mu0, mu1 = X[y == 0].mean(0), X[y == 1].mean(0)
        Xc = np.concatenate([X[y == 0] - mu0, X[y == 1] - mu1])
        n, p = Xc.shape
        nu = (Xc ** 2).sum() / (n * p)
        a = ledoit_wolf_shrinkage(Xc, assume_centered=True) if self.shrinkage == "auto" else self.shrinkage
        a = float(np.clip(a, 1e-3, 1.0))
        lam, beta = a * nu, (1 - a) / n
        d = mu1 - mu0
        if beta > 0:
            inner = np.linalg.solve(lam / beta * np.eye(n) + Xc @ Xc.T, Xc @ d)
            self.w_ = (d - Xc.T @ inner) / lam
        else:
            self.w_ = d / lam
        self.shrinkage_ = a
        self.scale_ = (X @ self.w_).std() + 1e-12          # 分數先標準化，機率才不會全擠在 0 / 1
        self.lr_ = LogisticRegression(C=1.0, class_weight="balanced").fit((X @ self.w_ / self.scale_)[:, None], y)
        self.classes_ = self.lr_.classes_
        return self

    def predict_proba(self, X):
        return self.lr_.predict_proba((np.asarray(X, dtype=np.float64) @ self.w_ / self.scale_)[:, None])


class ProtoHead(ClassifierMixin, BaseEstimator):
    """原型相似度：算練習題裡惡性、良性的平均向量（原型），
    每顆結節變成 2 個數字 =「跟惡性原型多像」「跟良性原型多像」（cosine），再用 LR 判斷"""

    def __init__(self, C=1.0):
        self.C = C

    def _sim(self, X):
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        return Xn @ self.protos_.T

    def fit(self, X, y):
        P = np.stack([X[y == 0].mean(0), X[y == 1].mean(0)])
        self.protos_ = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-8)
        self.lr_ = LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000).fit(self._sim(X), y)
        self.classes_ = self.lr_.classes_
        return self

    def predict_proba(self, X):
        return self.lr_.predict_proba(self._sim(X))


class StackHead(ClassifierMixin, BaseEstimator):
    """分組堆疊：每一組特徵（例如 32 mm、64 mm、衍生特徵）各訓練一個 LR（C 自己用交叉驗證挑），
    用練習題內部交叉驗證的預測機率當成新的特徵（每組 1 個數字），最後一個小 LR 把它們合起來"""

    def __init__(self, block_ids=(), C_meta=1.0, seed=0):
        self.block_ids = block_ids
        self.C_meta = C_meta
        self.seed = seed

    def _base(self):
        return LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1], cv=3, scoring="roc_auc",
                                    class_weight="balanced", max_iter=5000)

    def _logit(self, p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def fit(self, X, y):
        b = np.asarray(self.block_ids)
        self.blocks_ = [np.where(b == k)[0] for k in np.unique(b)]
        cv = StratifiedKFold(3, shuffle=True, random_state=self.seed)
        Z = np.column_stack([self._logit(cross_val_predict(self._base(), X[:, c], y, cv=cv,
                                                           method="predict_proba")[:, 1])
                             for c in self.blocks_])
        self.models_ = [self._base().fit(X[:, c], y) for c in self.blocks_]
        self.meta_ = LogisticRegression(C=self.C_meta, class_weight="balanced", max_iter=5000).fit(Z, y)
        self.classes_ = self.meta_.classes_
        return self

    def predict_proba(self, X):
        Z = np.column_stack([self._logit(m.predict_proba(X[:, c])[:, 1])
                             for m, c in zip(self.models_, self.blocks_)])
        return self.meta_.predict_proba(Z)


def stability_scores(X: np.ndarray, aug: np.ndarray) -> np.ndarray:
    """每一維的穩定度（ICC）= 不同結節之間的變異 /（不同結節之間 + 同一顆結節換角度的變異）
    1 = 只跟結節有關，0 = 只跟角度 / 雜訊有關。不用答案（label），所以用全部資料算不會洩漏"""
    V = np.concatenate([X[:, None], aug], axis=1)          # (結節, 1 + n_aug, 維度)
    within = V.var(axis=1).mean(axis=0)
    between = V.mean(axis=1).var(axis=0)
    return between / (between + within + 1e-12)


def build_model(args, n_extra: int = 0, block_ids=None):
    if args.head == "lr":
        head = LogisticRegression(class_weight="balanced", max_iter=5000)
        grid = {"featureaug__estimator__C": [1e-4, 1e-3, 1e-2, 1e-1, 1.0]}
    elif args.head == "l1":
        head = LogisticRegression(l1_ratio=1.0, solver="liblinear", class_weight="balanced", max_iter=5000)
        grid = {"featureaug__estimator__C": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]}
    elif args.head == "lda":
        head = ShrinkLDA()
        grid = {"featureaug__estimator__shrinkage": ["auto", 0.3, 0.6, 0.9]}
    elif args.head == "proto":
        head = ProtoHead()
        grid = {"featureaug__estimator__C": [0.01, 1.0, 100.0]}
    elif args.head == "stack":
        head = StackHead(block_ids=tuple(block_ids), seed=args.seed)
        grid = {"featureaug__estimator__C_meta": [0.1, 1.0]}
    else:
        head = TorchMLP(mixup_alpha=args.mixup_alpha if args.feat_aug == "mixup" else 0.0, seed=args.seed)
        grid = {"featureaug__estimator__weight_decay": [1e-3, 1e-2, 1e-1]}
    method = args.feat_aug if args.feat_aug in ("smote", "gauss") else "none"
    steps = [StandardScaler()]
    if n_extra and not args.no_curia and args.head != "stack":
        steps.append(ExtraWeight(n_extra=n_extra))
        grid["extraweight__weight"] = [1.0, 5.0, 20.0]
    if args.pca:
        steps.append(PCA(n_components=args.pca, random_state=args.seed))
    steps.append(FeatureAug(head, method=method, ratio=args.fa_ratio, sigma=args.fa_sigma, seed=args.seed))
    return make_pipeline(*steps), grid


# ===== 3. 指標 =====
def choose_threshold(y, p, method: str, target_sens: float) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    thr = np.clip(thr, 0, 1)
    if method == "youden":                  # 敏感度 + 特異度 最大
        return float(thr[np.argmax(tpr - fpr)])
    if method == "sens":                    # 敏感度 ≥ 目標時，特異度最高的門檻
        return float(thr[np.argmax(tpr >= target_sens)])
    if method == "f1":
        prec, rec, t = precision_recall_curve(y, p)
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        return float(t[np.argmax(f1)])
    return 0.5


def metrics(y, p, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: a / b if b else float("nan")
    sens, ppv = div(tp, tp + fn), div(tp, tp + fp)
    two_class = len(np.unique(y)) == 2
    return {
        "AUC": roc_auc_score(y, p) if two_class else float("nan"),
        "PR-AUC": average_precision_score(y, p) if two_class else float("nan"),
        "敏感度": sens,
        "特異度": div(tn, tn + fp),
        "PPV": ppv,
        "NPV": div(tn, tn + fn),
        "F1": div(2 * sens * ppv, sens + ppv) if tp else 0.0,
        "準確率": (tp + tn) / len(y),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


METRIC_KEYS = ["AUC", "PR-AUC", "敏感度", "特異度", "PPV", "NPV", "F1", "準確率"]


def bootstrap_ci(y, p, pred, groups, n=1000, seed=0) -> dict:
    """以病人為單位重抽，算每個指標的 95% 信賴區間"""
    rng = np.random.default_rng(seed)
    pts = np.unique(groups)
    idx_by_pt = [np.where(groups == g)[0] for g in pts]
    rows = []
    for _ in range(n):
        idx = np.concatenate([idx_by_pt[i] for i in rng.integers(0, len(pts), len(pts))])
        if len(np.unique(y[idx])) == 2:
            m = metrics(y[idx], p[idx], pred[idx])
            rows.append([m[k] for k in METRIC_KEYS])
    lo, hi = np.nanpercentile(np.array(rows), [2.5, 97.5], axis=0)
    return {k: (float(a), float(b)) for k, a, b in zip(METRIC_KEYS, lo, hi)}


def plot_curves(y, p, pred, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    fpr, tpr, _ = roc_curve(y, p)
    m = metrics(y, p, pred)
    ax[0].plot(fpr, tpr, label=f"AUC = {m['AUC']:.3f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].plot(1 - m["特異度"], m["敏感度"], "ro", label="選定門檻")
    ax[0].set(xlabel="1 − 特異度", ylabel="敏感度", title="ROC")
    prec, rec, _ = precision_recall_curve(y, p)
    ax[1].plot(rec, prec, label=f"PR-AUC = {m['PR-AUC']:.3f}")
    ax[1].axhline(y.mean(), color="k", ls="--", lw=0.8, label=f"盲猜 = {y.mean():.3f}")
    ax[1].plot(m["敏感度"], m["PPV"], "ro", label="選定門檻")
    ax[1].set(xlabel="敏感度 (Recall)", ylabel="PPV (Precision)", title="Precision-Recall")
    for a in ax:
        a.legend(loc="lower right")
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ===== 4. 交叉驗證 =====
def run_name(args) -> str:
    if args.name:
        return args.name
    parts = [args.head, "s" + "-".join(map(str, args.scales or ["all"])), args.planes, args.pooling,
             args.plane_agg]
    if args.norm != "none":
        parts.append(args.norm)
    if args.consistency:
        parts.append("cons")
    if args.aug_mean:
        parts.append("augmean")
    if args.pca:
        parts.append(f"pca{args.pca}")
    if args.stable:
        parts.append(f"stable{args.stable:g}")
    if args.use_aug:
        parts.append("imgaug")
    if args.tta:
        parts.append("tta")
    if args.extra:
        parts.append("x-" + "-".join(args.extra))
    if args.no_curia:
        parts[1:5] = ["no-curia"]
    if args.feat_aug != "none":
        parts.append(args.feat_aug)
    parts.append(f"thr-{args.threshold}")
    return "_".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--name", default=None, help="結果資料夾名稱（預設依設定自動命名）")
    # 特徵擴充
    ap.add_argument("--scales", type=int, nargs="+", default=None, help="用哪些尺度（預設全部）")
    ap.add_argument("--planes", choices=["ortho", "all"], default="all", help="ortho = 3 正交面；all = 9 切面")
    ap.add_argument("--pooling", choices=["cls", "cls+mean"], default="cls+mean")
    ap.add_argument("--plane-agg", choices=["mean", "mean+std", "concat"], default="mean",
                    help="多個切面怎麼合成一個向量（mean+std：平均再加切面之間的標準差，維度 ×2）")
    ap.add_argument("--norm", choices=["none", "l2", "sqrt", "sqrt+l2"], default="none",
                    help="切面合併前先調整數值：l2 = 每個向量縮成長度 1；sqrt = sign(x)·√|x|")
    ap.add_argument("--consistency", action="store_true",
                    help="加一致性分數：切面之間、尺度之間的 cosine 相似度（每顆結節多幾個數字）")
    ap.add_argument("--aug-mean", action="store_true",
                    help="原圖和擴增版本的特徵先平均成一份再訓練 / 預測（不能配 --use-aug / --tta）")
    ap.add_argument("--pca", type=int, default=0, help="標準化後先降到幾維（0 = 不降）")
    ap.add_argument("--stable", type=float, default=0.0,
                    help="只留對擴增最穩定的這個比例的 Curia-2 維度，例如 0.25（0 = 不篩；需要 aug_features）")
    # 擴增
    ap.add_argument("--use-aug", action="store_true", help="把擴增影像的特徵加進練習題")
    ap.add_argument("--tta", action="store_true", help="考試時把原圖和擴增版本的預測平均")
    ap.add_argument("--feat-aug", choices=["none", "smote", "gauss", "mixup"], default="none",
                    help="特徵空間擴增（mixup 只能配 --head mlp）")
    ap.add_argument("--fa-ratio", type=float, default=1.0, help="smote / gauss：惡性補到 良性數 × 這個比例")
    ap.add_argument("--fa-sigma", type=float, default=0.1, help="gauss：雜訊標準差（標準化後的單位）")
    ap.add_argument("--mixup-alpha", type=float, default=0.4)
    # 衍生特徵
    ap.add_argument("--extra", nargs="+", default=[], choices=["size", "hu", "growth", "all"],
                    help="加進哪些衍生特徵")
    ap.add_argument("--no-curia", action="store_true", help="不用 Curia-2 特徵，只用 --extra")
    # 分類頭與評估
    ap.add_argument("--head", choices=["lr", "l1", "lda", "proto", "stack", "mlp"], default="lr")
    ap.add_argument("--threshold", choices=["youden", "f1", "sens", "0.5"], default="youden",
                    help="判斷門檻怎麼挑（都只用練習題挑）")
    ap.add_argument("--target-sens", type=float, default=0.9, help="--threshold sens 時的目標敏感度")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.feat_aug == "mixup" and args.head != "mlp":
        raise SystemExit("mixup 會產生介於 0～1 的標籤，只能配 --head mlp")
    if args.aug_mean and (args.use_aug or args.tta):
        raise SystemExit("--aug-mean 已經把擴增版本平均進每顆結節，不能再配 --use-aug / --tta")
    if args.consistency and args.no_curia:
        raise SystemExit("--consistency 是從 Curia-2 特徵算的，不能配 --no-curia")
    X, aug, y, groups, ann, cons = load(args.npz, args.scales, args.planes, args.pooling, args.plane_agg,
                                        args.norm, args.consistency)
    if (args.use_aug or args.tta or args.aug_mean) and aug is None:
        raise SystemExit("這個特徵檔沒有 aug_features，請用 stream_curia2.py --n-aug 抽")
    if args.no_curia and not args.extra:
        raise SystemExit("--no-curia 要搭配 --extra")
    if args.head == "stack" and args.pca:
        raise SystemExit("--head stack 不能配 --pca（降維後就分不出哪幾維屬於哪一組）")

    # 每一維屬於哪一組（給 stack 用）：新格式、切面平均時每個尺度一組；其他情況 Curia-2 整個一組
    with np.load(args.npz) as d:
        n_scales = (len(args.scales) if args.scales else len(d["scales"])) if "scales" in d.files else 1
    per = (X.shape[1] // n_scales if args.plane_agg in ("mean", "mean+std") and X.shape[1] % n_scales == 0
           else X.shape[1])
    block_ids = np.arange(X.shape[1]) // per
    if args.no_curia:
        block_ids = np.zeros(0, int)

    if args.stable and not args.no_curia:
        if aug is None:
            raise SystemExit("--stable 需要 aug_features")
        sc = stability_scores(X, aug)
        keep = np.sort(np.argsort(sc)[::-1][:max(int(X.shape[1] * args.stable), 1)])
        print(f"穩定性篩選：{X.shape[1]} 維 → {len(keep)} 維（留下的 ICC ≥ {sc[keep].min():.2f}，"
              f"全部中位數 {np.median(sc):.2f}）")
        X, aug, block_ids = X[:, keep], aug[:, :, keep], block_ids[keep]

    # 少量但重要的特徵（一致性分數、衍生特徵）接在 Curia-2 後面，ExtraWeight 會一起加權
    n_small = 0
    if cons is not None:
        C, Ca, cons_names = cons
        X = np.concatenate([X, C], axis=1)
        if aug is not None:
            aug = np.concatenate([aug, Ca], axis=2)
        block_ids = np.concatenate([block_ids, np.full(C.shape[1], block_ids.max() + 1)])
        n_small += C.shape[1]
        print(f"一致性分數 {C.shape[1]} 個：{', '.join(cons_names)}")

    if args.extra:
        E, extra_names = load_extra(args.npz, ann, args.extra)
        if args.no_curia:
            X = E
            aug = np.repeat(E[:, None], aug.shape[1], axis=1) if aug is not None else None
        else:
            X = np.concatenate([X, E], axis=1)
            if aug is not None:
                aug = np.concatenate([aug, np.repeat(E[:, None], aug.shape[1], axis=1)], axis=2)
        print(f"衍生特徵 {len(extra_names)} 個：{', '.join(extra_names)}")
        block_ids = np.concatenate([block_ids, np.full(len(extra_names), block_ids.max() + 1 if len(block_ids) else 0)])
        n_small += len(extra_names)

    if args.aug_mean:
        # 不看答案、每顆結節自己平均自己，所以練習題和考試題都可以做，不會洩漏
        X = np.concatenate([X[:, None], aug], axis=1).mean(axis=1)
        print(f"擴增平均：每顆結節的原圖 + {aug.shape[1]} 個擴增版本平均成一份")
        aug = None
    name = run_name(args)
    out_dir = os.path.join(RESULTS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[{name}]")
    print(f"資料：{len(y)} 顆結節（惡性 {y.sum()}、良性 {(y == 0).sum()}），{len(np.unique(groups))} 位病人，"
          f"特徵 {X.shape[1]} 維" + (f"，每顆另有 {aug.shape[1]} 個擴增版本" if aug is not None else ""))

    model, grid = build_model(args, n_small, block_ids)
    outer = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.full(len(y), np.nan)
    pred = np.zeros(len(y), dtype=int)
    fold_rows = []
    for k, (tr, te) in enumerate(outer.split(X, y, groups), 1):
        # 練習題：原圖 (+ 擴增版本，病人 ID 跟原圖一樣，所以內層分組時會跟原圖在同一邊)
        Xtr, ytr, gtr, is_aug = X[tr], y[tr], groups[tr], np.zeros(len(tr), bool)
        if args.use_aug:
            n_aug = aug.shape[1]
            Xtr = np.concatenate([Xtr, aug[tr].reshape(-1, X.shape[1])])
            ytr = np.concatenate([ytr, np.repeat(y[tr], n_aug)])
            gtr = np.concatenate([gtr, np.repeat(groups[tr], n_aug)])
            is_aug = np.concatenate([is_aug, np.ones(len(tr) * n_aug, bool)])

        # 內層：驗證題只留原圖（擴增版本只拿來練習）
        inner = StratifiedGroupKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed)
        splits = [(a, b[~is_aug[b]]) for a, b in inner.split(Xtr, ytr, gtr)]
        search = GridSearchCV(model, grid, scoring="roc_auc", cv=splits, n_jobs=1)
        search.fit(Xtr, ytr)

        # 門檻：用最佳超參數在內層重做一次，拿驗證題的預測來挑
        iy, ip = [], []
        for a, b in splits:
            m = clone(search.best_estimator_).fit(Xtr[a], ytr[a])
            iy.append(ytr[b])
            ip.append(m.predict_proba(Xtr[b])[:, 1])
        thr = choose_threshold(np.concatenate(iy), np.concatenate(ip), args.threshold, args.target_sens)

        # 考試題
        p = search.predict_proba(X[te])[:, 1]
        if args.tta:
            p = np.mean([p] + [search.predict_proba(aug[te, j])[:, 1] for j in range(aug.shape[1])], axis=0)
        oof[te], pred[te] = p, (p >= thr).astype(int)
        m = metrics(y[te], p, pred[te])
        best = search.best_params_[next(k for k in search.best_params_ if "estimator__" in k)]
        if "extraweight__weight" in search.best_params_:
            best = f"{best:g} / 衍生×{search.best_params_['extraweight__weight']:g}"
        fold_rows.append({"折": k, "結節數": len(te), "惡性": int(y[te].sum()), "超參數": best,
                          "門檻": round(thr, 4)} | {kk: m[kk] for kk in METRIC_KEYS})
        print(f"  第 {k} 折：AUC {m['AUC']:.3f}  PR-AUC {m['PR-AUC']:.3f}  敏感度 {m['敏感度']:.2f}  "
              f"特異度 {m['特異度']:.2f}  （超參數 {best}、門檻 {thr:.3f}）")

    folds = pd.DataFrame(fold_rows)
    overall = metrics(y, oof, pred)
    ci = bootstrap_ci(y, oof, pred, groups, n=args.n_boot, seed=args.seed)

    print(f"\n整體（{args.folds} 折考試題合併，95% 信賴區間以病人為單位 bootstrap）")
    print(f"{'指標':<6}{'數值':>8}{'95% CI':>20}{'各折平均 ± 標準差':>22}")
    for kk in METRIC_KEYS:
        lo, hi = ci[kk]
        print(f"{kk:<6}{overall[kk]:>8.3f}{f'{lo:.3f} ~ {hi:.3f}':>20}"
              f"{f'{folds[kk].mean():.3f} ± {folds[kk].std():.3f}':>22}")
    print(f"PR-AUC 的盲猜基準 = 惡性比例 {y.mean():.3f}")
    print(f"混淆矩陣：惡性 {overall['TP'] + overall['FN']} 顆抓到 {overall['TP']} 顆；"
          f"良性 {overall['TN'] + overall['FP']} 顆誤判 {overall['FP']} 顆")

    # 存檔
    folds.to_csv(os.path.join(out_dir, "folds.csv"), index=False)
    pd.DataFrame({"AnnotationID": ann, "PatientID": groups, "label": y,
                  "prob_malignant": oof, "pred": pred}).to_csv(os.path.join(out_dir, "oof.csv"), index=False)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"args": vars(args), "overall": overall, "ci95": ci}, f, ensure_ascii=False, indent=2)
    plot_curves(y, oof, pred, os.path.join(out_dir, "curves.png"), name)

    row = {"name": name, "n": len(y), "dim": X.shape[1]}
    for kk in METRIC_KEYS:
        row[kk] = round(overall[kk], 4)
        row[f"{kk}_CI"] = f"{ci[kk][0]:.3f}~{ci[kk][1]:.3f}"
    summary = os.path.join(RESULTS_DIR, "summary.csv")
    old = pd.read_csv(summary) if os.path.exists(summary) else pd.DataFrame()
    if len(old):
        old = old[old["name"] != name]
    pd.concat([old, pd.DataFrame([row])]).to_csv(summary, index=False)
    print(f"\n結果存在 {out_dir}（folds.csv、oof.csv、metrics.json、curves.png），比較表 {summary}")


if __name__ == "__main__":
    main()
