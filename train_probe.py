"""用 Curia-2 特徵訓練簡單的判斷器（logistic regression），評估良性 / 惡性分得好不好

做法
- Curia-2 不動，只在特徵後面接 logistic regression（linear probe）
- 依「病人」分組做交叉驗證：同一個病人的結節只會在練習題或考試題其中一邊
- 每一輪都用練習題內部再分組，挑正則化強度 C（考試題完全不參與挑選）
- 有 aug_features 且加 --use-aug 時，擴增版本只加進練習題

用法
    python train_probe.py                                  # 預設讀 data/curia2_stream/curia2_features_all.npz
    python train_probe.py --npz archive/curia2_features.npz --folds 3
    python train_probe.py --use-aug
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NPZ = os.path.join(BASE_DIR, "data", "curia2_stream", "curia2_features_all.npz")
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def load(npz_path: str):
    d = np.load(npz_path, allow_pickle=True)
    X, y, ann = d["features"], d["labels"].astype(int), d["annotation_ids"].astype(str)
    # 舊的特徵檔沒有 patient_ids：AnnotationID 的第一段就是 PatientID（例 120570_1_20010102）
    groups = d["patient_ids"].astype(str) if "patient_ids" in d.files else np.array([a.split("_")[0] for a in ann])
    aug = d["aug_features"] if "aug_features" in d.files else None
    return X, y, groups, ann, aug


def bootstrap_auc_ci(y, p, groups, n=2000, seed=0):
    """以病人為單位重抽，算 AUC 的 95% 信賴區間"""
    rng = np.random.default_rng(seed)
    pts = np.unique(groups)
    idx_by_pt = {g: np.where(groups == g)[0] for g in pts}
    aucs = []
    for _ in range(n):
        idx = np.concatenate([idx_by_pt[g] for g in rng.choice(pts, len(pts), replace=True)])
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-aug", action="store_true", help="把擴增版本加進練習題")
    args = ap.parse_args()

    X, y, groups, ann, aug = load(args.npz)
    if args.use_aug and aug is None:
        raise SystemExit("這個特徵檔沒有 aug_features，請先用 stream_curia2.py --n-aug 抽")
    print(f"資料：{len(y)} 顆結節（惡性 {y.sum()}、良性 {(y == 0).sum()}），{len(np.unique(groups))} 位病人，"
          f"特徵 {X.shape[1]} 維")

    outer = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.full(len(y), np.nan)
    fold_rows = []
    for k, (tr, te) in enumerate(outer.split(X, y, groups), 1):
        Xtr, ytr, gtr = X[tr], y[tr], groups[tr]
        if args.use_aug:   # (結節數, n_aug, dim) → 每個擴增版本當成一筆新的練習資料，病人 ID 跟原本一樣
            n_aug = aug.shape[1]
            Xtr = np.concatenate([Xtr, aug[tr].reshape(-1, X.shape[1])])
            ytr = np.concatenate([ytr, np.repeat(y[tr], n_aug)])
            gtr = np.concatenate([gtr, np.repeat(groups[tr], n_aug)])

        model = make_pipeline(StandardScaler(),
                              LogisticRegression(class_weight="balanced", max_iter=5000))
        inner = StratifiedGroupKFold(n_splits=min(3, args.folds), shuffle=True, random_state=args.seed)
        search = GridSearchCV(model, {"logisticregression__C": C_GRID}, scoring="roc_auc", cv=inner)
        search.fit(Xtr, ytr, groups=gtr)

        oof[te] = search.predict_proba(X[te])[:, 1]
        auc = roc_auc_score(y[te], oof[te]) if len(np.unique(y[te])) == 2 else float("nan")
        fold_rows.append((k, len(te), int(y[te].sum()), search.best_params_["logisticregression__C"], auc))

    print("\n各輪結果（考試題）")
    print(f"{'輪':>3} {'結節數':>6} {'惡性':>5} {'挑到的 C':>9} {'AUC':>6}")
    for k, n, m, c, auc in fold_rows:
        print(f"{k:>3} {n:>6} {m:>5} {c:>9g} {auc:>6.3f}")

    auc = roc_auc_score(y, oof)
    lo, hi = bootstrap_auc_ci(y, oof, groups)
    tn, fp, fn, tp = confusion_matrix(y, oof >= 0.5).ravel()
    print(f"\n整體 AUC = {auc:.3f}（95% 信賴區間 {lo:.3f} ~ {hi:.3f}）")
    print(f"門檻 0.5：敏感度（惡性抓到幾成）{tp / (tp + fn):.2f}、特異度（良性判對幾成）{tn / (tn + fp):.2f}")
    print(f"  惡性 {tp + fn} 顆中抓到 {tp} 顆；良性 {tn + fp} 顆中誤判 {fp} 顆")

    out_csv = os.path.splitext(args.npz)[0] + "_oof.csv"
    pd.DataFrame({"AnnotationID": ann, "PatientID": groups, "label": y, "prob_malignant": oof}).to_csv(out_csv, index=False)
    print(f"\n每顆結節的預測機率已存到 {out_csv}")


if __name__ == "__main__":
    main()
