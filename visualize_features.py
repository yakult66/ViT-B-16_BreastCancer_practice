"""把 Curia-2 特徵降到 2D（PCA、t-SNE）畫出來，看良性 / 惡性在特徵空間裡分不分得開

只用來檢查，不影響模型。t-SNE 的距離和群大小沒有實際意義，只看「同類有沒有聚在一起」。

用法
    python visualize_features.py                          # 預設設定（同 train_head.py）
    python visualize_features.py --planes ortho --pooling cls
    python visualize_features.py --with-aug               # 同時畫出擴增版本，看擴增後有沒有跑太遠
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from train_head import DEFAULT_NPZ, RESULTS_DIR, load

plt.rcParams["font.family"] = ["Heiti TC"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--scales", type=int, nargs="+", default=None)
    ap.add_argument("--planes", choices=["ortho", "all"], default="all")
    ap.add_argument("--pooling", choices=["cls", "cls+mean"], default="cls+mean")
    ap.add_argument("--plane-agg", choices=["mean", "concat"], default="mean")
    ap.add_argument("--with-aug", action="store_true", help="把擴增版本也畫上去（淡色小點）")
    ap.add_argument("--perplexity", type=float, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    X, aug, y, _, _ = load(args.npz, args.scales, args.planes, args.pooling, args.plane_agg)
    n = len(y)
    if args.with_aug:
        if aug is None:
            raise SystemExit("這個特徵檔沒有 aug_features")
        X_all = np.concatenate([X, aug.reshape(-1, X.shape[1])])
        y_all = np.concatenate([y, np.repeat(y, aug.shape[1])])
    else:
        X_all, y_all = X, y

    Z = StandardScaler().fit_transform(X_all)
    pca = PCA(n_components=min(50, Z.shape[1], len(Z) - 1), random_state=args.seed).fit(Z)
    P = pca.transform(Z)
    print(f"PCA 前 2 維解釋 {pca.explained_variance_ratio_[:2].sum():.1%} 變異，"
          f"前 {P.shape[1]} 維解釋 {pca.explained_variance_ratio_.sum():.1%}")
    print("t-SNE 計算中（資料多時要幾分鐘）...")
    T = TSNE(n_components=2, perplexity=min(args.perplexity, (len(Z) - 1) / 3),
             init="pca", random_state=args.seed).fit_transform(P)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, E, title in [(axes[0], P[:, :2], "PCA（前 2 維）"), (axes[1], T, "t-SNE（PCA 50 維後）")]:
        if args.with_aug:
            for lab, c in [(0, "tab:blue"), (1, "tab:red")]:
                m = y_all[n:] == lab
                ax.scatter(*E[n:][m].T, s=3, c=c, alpha=0.12)
        # 良性先畫、惡性後畫，惡性才不會被蓋住
        ax.scatter(*E[:n][y == 0].T, s=8, c="tab:blue", alpha=0.45, label=f"良性 ({(y == 0).sum()})")
        ax.scatter(*E[:n][y == 1].T, s=14, c="tab:red", alpha=0.8, label=f"惡性 ({y.sum()})")
        ax.set_title(title)
        ax.legend()
        ax.set_xticks([])
        ax.set_yticks([])
    tag = f"{args.planes}_{args.pooling}_{args.plane_agg}" + ("_aug" if args.with_aug else "")
    fig.suptitle(f"Curia-2 特徵空間  {tag}  （{X.shape[1]} 維）")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"feature_space_{tag}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"已存到 {path}")


if __name__ == "__main__":
    main()
