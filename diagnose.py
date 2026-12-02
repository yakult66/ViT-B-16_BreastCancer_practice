"""診斷：模型是「死背」（過擬合）、「學不起來」（欠擬合），還是「資料不夠」？

畫兩張圖（都是依病人分組的交叉驗證，跟 train_head.py 一樣）：
1. 驗證曲線：正則化強度 C 從強到弱，練習題 AUC vs 考試題 AUC
   - 兩條線差很多（練習 ≈ 1、考試低很多）→ 過擬合，模型在背練習題
   - 兩條線都低、靠很近 → 欠擬合，特徵本身不夠好，要換 / 加特徵
2. 學習曲線：練習題用 20%～100%，考試題 AUC 怎麼變
   - 一路還在往上 → 資料不夠，多給資料就會進步
   - 已經平了 → 再多資料也沒用，要改特徵或模型

用法
    python diagnose.py                                              # 新流程的特徵
    python diagnose.py --npz data/curia2_stream/curia2_features_all.npz   # 舊試跑資料
    python diagnose.py --extra size hu                              # 加衍生特徵
    python diagnose.py --extra size hu --no-curia                   # 只用衍生特徵
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_head import DEFAULT_NPZ, RESULTS_DIR, load, load_extra

plt.rcParams["font.family"] = ["Heiti TC"]
C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def fit_auc(Xtr, ytr, Xte, yte, C):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    m.fit(Xtr, ytr)
    return (roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]),
            roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--extra", nargs="+", default=[], choices=["size", "hu", "growth", "all"])
    ap.add_argument("--no-curia", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3, help="換幾種分法重複，讓曲線比較穩")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    X, _, y, groups, ann = load(args.npz)
    if args.extra:
        E, _ = load_extra(args.npz, ann, args.extra)
        X = E if args.no_curia else np.concatenate([X, E], axis=1)
    tag = ("衍生特徵" if args.no_curia else "Curia-2") + (f" + {'/'.join(args.extra)}" if args.extra and not args.no_curia else "")
    print(f"{tag}：{len(y)} 顆（惡性 {y.sum()}），{X.shape[1]} 維")

    splits = []
    for r in range(args.repeats):
        cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + r)
        splits += list(cv.split(X, y, groups))

    # 1. 驗證曲線
    tr_auc, te_auc = np.zeros((len(C_GRID), len(splits))), np.zeros((len(C_GRID), len(splits)))
    for i, C in enumerate(C_GRID):
        for j, (tr, te) in enumerate(splits):
            tr_auc[i, j], te_auc[i, j] = fit_auc(X[tr], y[tr], X[te], y[te], C)
        print(f"  C={C:<8g} 練習 AUC {tr_auc[i].mean():.3f}   考試 AUC {te_auc[i].mean():.3f} ± {te_auc[i].std():.3f}")
    best = int(np.argmax(te_auc.mean(1)))
    C_best = C_GRID[best]

    # 2. 學習曲線（用最好的 C；練習題依病人抽一部分）
    fracs = [0.2, 0.4, 0.6, 0.8, 1.0]
    rng = np.random.default_rng(args.seed)
    lc_tr, lc_te = np.zeros((len(fracs), len(splits))), np.zeros((len(fracs), len(splits)))
    n_mal = np.zeros(len(fracs))
    for i, f in enumerate(fracs):
        for j, (tr, te) in enumerate(splits):
            pts = np.unique(groups[tr])
            keep = rng.choice(pts, max(int(len(pts) * f), 2), replace=False)
            sub = tr[np.isin(groups[tr], keep)]
            if len(np.unique(y[sub])) < 2:
                lc_tr[i, j] = lc_te[i, j] = np.nan
                continue
            lc_tr[i, j], lc_te[i, j] = fit_auc(X[sub], y[sub], X[te], y[te], C_best)
            n_mal[i] += y[sub].sum() / len(splits)
        print(f"  練習資料 {f:.0%}（約 {n_mal[i]:.0f} 顆惡性）：考試 AUC {np.nanmean(lc_te[i]):.3f}")

    # 畫圖
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    xs = np.arange(len(C_GRID))
    for arr, lab, col in [(tr_auc, "練習題", "tab:blue"), (te_auc, "考試題", "tab:red")]:
        m, s = arr.mean(1), arr.std(1)
        ax[0].plot(xs, m, "o-", color=col, label=lab)
        ax[0].fill_between(xs, m - s, m + s, color=col, alpha=0.15)
    ax[0].axvline(best, color="k", ls=":", label=f"考試最好 C={C_best:g}")
    ax[0].set_xticks(xs, [f"{c:g}" for c in C_GRID])
    ax[0].set(xlabel="C（往右 = 限制越少，越容易死背）", ylabel="AUC", ylim=(0.4, 1.02),
              title="① 驗證曲線：兩條線的差距 = 死背的程度")
    ax[0].legend(loc="lower left")
    gap = tr_auc[best].mean() - te_auc[best].mean()
    ax[0].text(best, 0.45, f" 差距 {gap:.2f}", fontsize=11)

    for arr, lab, col in [(lc_tr, "練習題", "tab:blue"), (lc_te, "考試題", "tab:red")]:
        m, s = np.nanmean(arr, 1), np.nanstd(arr, 1)
        ax[1].plot(n_mal, m, "o-", color=col, label=lab)
        ax[1].fill_between(n_mal, m - s, m + s, color=col, alpha=0.15)
    ax[1].set(xlabel="練習題裡的惡性顆數", ylabel="AUC", ylim=(0.4, 1.02),
              title=f"② 學習曲線（C={C_best:g}）：考試線還在往上 = 資料不夠")
    ax[1].legend(loc="lower right")
    fig.suptitle(f"診斷  {tag}  {len(y)} 顆（惡性 {y.sum()}），{X.shape[1]} 維，"
                 f"{args.folds} 折 × {args.repeats} 次，陰影 = ±1 標準差")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.npz))[0] + ("_" + "-".join(args.extra) if args.extra else "") \
        + ("_nocuria" if args.no_curia else "")
    path = os.path.join(RESULTS_DIR, f"diagnose_{name}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")

    slope = np.nanmean(lc_te[-1]) - np.nanmean(lc_te[-2])
    print(f"\n最好的 C={C_best:g}：練習 {tr_auc[best].mean():.3f}、考試 {te_auc[best].mean():.3f}，差距 {gap:.3f}")
    print(f"學習曲線最後一段（80% → 100%）考試 AUC 變化 {slope:+.3f}")
    print(f"圖存在 {path}")


if __name__ == "__main__":
    main()
