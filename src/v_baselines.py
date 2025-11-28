
---

## 4. 生成式基线代码：`src/v_baselines.py`

下面是**完整脚本**，实现 V66 / V67 / V69 / V73 / V75，可直接运行：

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
v_baselines.py

极端噪声（sigma=3.0）下的 CIFAR-10 生成式基线：

- V66: 彩色 PCA + 每类对角 GMM
- V67: 灰度 + 空间高斯模糊 + PCA + GMM（空间域专家）
- V69: 灰度 DCT 低频 + GMM（频域专家）
- V73: 灰度 DCT 随机子空间集成（Massive Ensemble）
- V75: V67 + V69 + V73 的等权 log-likelihood 融合（总联盟）

用法示例：
    python v_baselines.py --variant V66
    python v_baselines.py --variant V67
    python v_baselines.py --variant V69
    python v_baselines.py --variant V73
    python v_baselines.py --variant V75
"""

import argparse
import time
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.fftpack import dct
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import accuracy_score
from tensorflow.keras.datasets import cifar10

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# 全局配置
# ============================================================
SEED = 42
np.random.seed(SEED)

NOISE_SIGMA = 3.0
N_CLASSES = 10

# V66: 彩色 PCA + GMM
V66_PCA_DIM = 40
V66_GMM_COMPONENTS = 5

# V67: 灰度 + 模糊 + PCA + GMM
V67_BLUR_SIGMA = 1.5
V67_PCA_DIM = 20
V67_GMM_COMPONENTS = 5

# V69: 灰度 DCT 低频
V69_DCT_KEEP = 6
V69_GMM_COMPONENTS = 5

# V73/V75: DCT 随机子空间集成
V73_DCT_POOL = 8   # 8x8 低频池 -> 64 维
V73_ENSEMBLE_COUNT = 200
V73_SUBSPACE_DIM = 20
V73_GMM_COMPONENTS = 5

# GMM 协方差正则
GMM_REG = 1e-6


# ============================================================
# 通用工具函数
# ============================================================
def add_noise_fixed(x, sigma, rng):
    """
    对整批图像一次性加噪。
    使用给定的 rng，以保证不同模型之间公平对比。
    """
    eps = rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return np.clip(x + eps, 0.0, 1.0)


def dct2(a):
    """2D DCT，正交归一化。"""
    return dct(dct(a.T, norm="ortho").T, norm="ortho")


def load_cifar10_noisy(sigma=NOISE_SIGMA, seed=SEED):
    """
    加载 CIFAR-10，并在训练集 / 测试集上分别加噪。
    返回：
        x_tr_noisy, y_tr, x_te_noisy, y_te
    """
    (x_tr, y_tr), (x_te, y_te) = cifar10.load_data()
    y_tr = y_tr.flatten()
    y_te = y_te.flatten()

    x_tr = x_tr.astype("float32") / 255.0
    x_te = x_te.astype("float32") / 255.0

    rng = np.random.RandomState(seed)
    x_tr_noisy = add_noise_fixed(x_tr, sigma=sigma, rng=rng)
    x_te_noisy = add_noise_fixed(x_te, sigma=sigma, rng=rng)

    return x_tr_noisy, y_tr, x_te_noisy, y_te


# ============================================================
# V66: 彩色 PCA + GMM
# ============================================================
class ColorPCAExpert:
    """
    V66: 直接在 RGB 像素 (3072) 上做 PCA，然后每类拟合对角 GMM。
    """

    def __init__(self, pca_dim=V66_PCA_DIM, n_components=V66_GMM_COMPONENTS):
        self.pca_dim = pca_dim
        self.n_components = n_components
        self.pca = PCA(n_components=pca_dim, random_state=SEED, whiten=False)
        self.gmms = []

    def _flatten_color(self, X):
        # X: [N, 32, 32, 3] -> [N, 3072]
        return X.reshape((X.shape[0], -1)).astype(np.float32)

    def fit(self, X, y):
        """
        在带噪训练集上拟合 PCA 和类特异 GMM。
        """
        X_flat = self._flatten_color(X)
        Z = self.pca.fit_transform(X_flat)

        self.gmms = []
        for c in range(N_CLASSES):
            Zc = Z[y == c]
            gmm = GaussianMixture(
                n_components=self.n_components,
                covariance_type="diag",
                reg_covar=GMM_REG,
                random_state=SEED,
                max_iter=200,
            )
            gmm.fit(Zc)
            self.gmms.append(gmm)

    def get_log_proba(self, X):
        """
        计算 log p(X | class)。
        返回形状 [N, 10] 的对数似然矩阵。
        """
        X_flat = self._flatten_color(X)
        Z = self.pca.transform(X_flat)

        N = Z.shape[0]
        logp = np.zeros((N, N_CLASSES), dtype=np.float32)
        for c, gmm in enumerate(self.gmms):
            logp[:, c] = gmm.score_samples(Z)
        return logp


# ============================================================
# V67: 灰度 + 空间模糊 + PCA + GMM
# ============================================================
class SpatialExpert:
    """
    V67: 灰度 + 高斯模糊 + 展平 + PCA + 每类对角 GMM
    """

    def __init__(self, blur_sigma=V67_BLUR_SIGMA, pca_dim=V67_PCA_DIM,
                 n_components=V67_GMM_COMPONENTS):
        self.blur_sigma = blur_sigma
        self.pca_dim = pca_dim
        self.n_components = n_components
        self.pca = PCA(n_components=pca_dim, random_state=SEED, whiten=False)
        self.gmms = []

    def _gray_blur_flatten(self, X):
        """
        X: [N, 32, 32, 3] -> 灰度 -> 高斯模糊 -> 展平 [N, 1024]
        """
        X_gray = X.mean(axis=3)   # [N, 32, 32]
        N = X_gray.shape[0]
        X_blur = np.zeros_like(X_gray)
        for i in range(N):
            X_blur[i] = gaussian_filter(X_gray[i], sigma=self.blur_sigma)
        return X_blur.reshape((N, -1)).astype(np.float32)

    def fit(self, X, y):
        X_feat = self._gray_blur_flatten(X)
        Z = self.pca.fit_transform(X_feat)

        self.gmms = []
        for c in range(N_CLASSES):
            Zc = Z[y == c]
            gmm = GaussianMixture(
                n_components=self.n_components,
                covariance_type="diag",
                reg_covar=GMM_REG,
                random_state=SEED,
                max_iter=200,
            )
            gmm.fit(Zc)
            self.gmms.append(gmm)

    def get_log_proba(self, X):
        X_feat = self._gray_blur_flatten(X)
        Z = self.pca.transform(X_feat)
        N = Z.shape[0]
        logp = np.zeros((N, N_CLASSES), dtype=np.float32)
        for c, gmm in enumerate(self.gmms):
            logp[:, c] = gmm.score_samples(Z)
        return logp


# ============================================================
# V69: 灰度 DCT 低频 + GMM
# ============================================================
class SpectralExpert:
    """
    V69: 灰度 -> 2D DCT -> 取 6x6 低频块 -> GMM
    """

    def __init__(self, dct_keep=V69_DCT_KEEP, n_components=V69_GMM_COMPONENTS):
        self.dct_keep = dct_keep
        self.n_components = n_components
        self.gmms = []

    def _dct_lowfreq(self, X):
        """
        X: [N, 32, 32, 3] -> 灰度 -> DCT2 -> 取 [0:dct_keep, 0:dct_keep] -> 展平
        """
        X_gray = X.mean(axis=3)  # [N, 32, 32]
        N = X_gray.shape[0]
        d = self.dct_keep
        feats = np.zeros((N, d * d), dtype=np.float32)
        for i in range(N):
            freq = dct2(X_gray[i])
            block = freq[:d, :d]
            feats[i] = block.flatten()
        return feats

    def fit(self, X, y):
        X_feat = self._dct_lowfreq(X)
        self.gmms = []
        for c in range(N_CLASSES):
            Xc = X_feat[y == c]
            gmm = GaussianMixture(
                n_components=self.n_components,
                covariance_type="diag",
                reg_covar=GMM_REG,
                random_state=SEED,
                max_iter=200,
            )
            gmm.fit(Xc)
            self.gmms.append(gmm)

    def get_log_proba(self, X):
        X_feat = self._dct_lowfreq(X)
        N = X_feat.shape[0]
        logp = np.zeros((N, N_CLASSES), dtype=np.float32)
        for c, gmm in enumerate(self.gmms):
            logp[:, c] = gmm.score_samples(X_feat)
        return logp


# ============================================================
# V73: 随机 DCT 子空间集成
# ============================================================
class EnsembleExpert:
    """
    V73: 在 DCT 8x8 低频池上构造多个随机子空间，每个子空间拟合一套 GMM，
    测试时对所有子模型的 log-likelihood 求平均。
    """

    def __init__(self,
                 pool_size=V73_DCT_POOL,
                 ensemble_count=V73_ENSEMBLE_COUNT,
                 subspace_dim=V73_SUBSPACE_DIM,
                 n_components=V73_GMM_COMPONENTS):
        self.pool_size = pool_size
        self.ensemble_count = ensemble_count
        self.subspace_dim = subspace_dim
        self.n_components = n_components
        self.estimators = []

    def _dct_pool(self, X):
        """
        X: [N, 32, 32, 3] -> 灰度 -> DCT2 -> 取 pool_size x pool_size 低频池 -> 64 维
        """
        X_gray = X.mean(axis=3)
        N = X_gray.shape[0]
        p = self.pool_size
        feats = np.zeros((N, p * p), dtype=np.float32)
        for i in range(N):
            freq = dct2(X_gray[i])
            block = freq[:p, :p]
            feats[i] = block.flatten()
        return feats

    def fit(self, X, y):
        X_pool = self._dct_pool(X)
        n_features = X_pool.shape[1]
        classes = np.unique(y)

        self.estimators = []
        print(f"[V73] Training {self.ensemble_count} random-subspace GMM experts...")
        for i in range(self.ensemble_count):
            rng = np.random.RandomState(SEED + i)
            feat_idx = rng.choice(n_features, self.subspace_dim, replace=False)
            X_sub = X_pool[:, feat_idx]

            models = {}
            for c in classes:
                Xc = X_sub[y == c]
                gmm = GaussianMixture(
                    n_components=self.n_components,
                    covariance_type="diag",
                    reg_covar=GMM_REG,
                    random_state=SEED + i,
                    max_iter=200,
                )
                gmm.fit(Xc)
                models[c] = gmm

            self.estimators.append({"idx": feat_idx, "models": models})

            if (i + 1) % 50 == 0:
                print(f"    ... {i + 1}/{self.ensemble_count}")

    def get_log_proba(self, X):
        X_pool = self._dct_pool(X)
        N = X_pool.shape[0]
        total_logp = np.zeros((N, N_CLASSES), dtype=np.float32)

        for est in self.estimators:
            idx = est["idx"]
            models = est["models"]
            X_sub = X_pool[:, idx]
            scores = np.zeros((N, N_CLASSES), dtype=np.float32)
            for c in range(N_CLASSES):
                scores[:, c] = models[c].score_samples(X_sub)
            total_logp += scores

        # 归一化，只是为了数值尺度和其他 expert 接近
        return total_logp / float(self.ensemble_count)


# ============================================================
# 各变体入口
# ============================================================
def run_v66(x_tr_noisy, y_tr, x_te_noisy, y_te):
    print("=== V66: Color PCA + GMM (Sigma=3.0) ===")
    expert = ColorPCAExpert()

    t0 = time.time()
    expert.fit(x_tr_noisy, y_tr)
    train_time = time.time() - t0

    t1 = time.time()
    logp = expert.get_log_proba(x_te_noisy)
    infer_time = time.time() - t1

    y_pred = np.argmax(logp, axis=1)
    acc = accuracy_score(y_te, y_pred) * 100.0

    print(f"[V66] Accuracy = {acc:.2f}% | Train = {train_time:.1f}s | Infer = {infer_time:.1f}s")
    return acc, train_time, infer_time, logp


def run_v67(x_tr_noisy, y_tr, x_te_noisy, y_te):
    print("=== V67: Gray + Blur + PCA + GMM (Sigma=3.0) ===")
    expert = SpatialExpert()

    t0 = time.time()
    expert.fit(x_tr_noisy, y_tr)
    train_time = time.time() - t0

    t1 = time.time()
    logp = expert.get_log_proba(x_te_noisy)
    infer_time = time.time() - t1

    y_pred = np.argmax(logp, axis=1)
    acc = accuracy_score(y_te, y_pred) * 100.0

    print(f"[V67] Accuracy = {acc:.2f}% | Train = {train_time:.1f}s | Infer = {infer_time:.1f}s")
    return acc, train_time, infer_time, logp


def run_v69(x_tr_noisy, y_tr, x_te_noisy, y_te):
    print("=== V69: Gray DCT low-freq + GMM (Sigma=3.0) ===")
    expert = SpectralExpert()

    t0 = time.time()
    expert.fit(x_tr_noisy, y_tr)
    train_time = time.time() - t0

    t1 = time.time()
    logp = expert.get_log_proba(x_te_noisy)
    infer_time = time.time() - t1

    y_pred = np.argmax(logp, axis=1)
    acc = accuracy_score(y_te, y_pred) * 100.0

    print(f"[V69] Accuracy = {acc:.2f}% | Train = {train_time:.1f}s | Infer = {infer_time:.1f}s")
    return acc, train_time, infer_time, logp


def run_v73(x_tr_noisy, y_tr, x_te_noisy, y_te):
    print("=== V73: Random DCT Subspace Ensemble (Sigma=3.0) ===")
    expert = EnsembleExpert()

    t0 = time.time()
    expert.fit(x_tr_noisy, y_tr)
    train_time = time.time() - t0

    t1 = time.time()
    logp = expert.get_log_proba(x_te_noisy)
    infer_time = time.time() - t1

    y_pred = np.argmax(logp, axis=1)
    acc = accuracy_score(y_te, y_pred) * 100.0

    print(f"[V73] Accuracy = {acc:.2f}% | Train = {train_time:.1f}s | Infer = {infer_time:.1f}s")
    return acc, train_time, infer_time, logp


def run_v75(x_tr_noisy, y_tr, x_te_noisy, y_te):
    """
    V75: 空间 + 频域 + 集成，总联盟。
    """
    print("=== V75: Grand Fusion (Spatial + Spectral + Ensemble) (Sigma=3.0) ===")

    # 1) Spatial (V67)
    print("\n[V75] Training Spatial Expert (V67)...")
    acc_s, t_s_tr, t_s_inf, logp_s = run_v67(x_tr_noisy, y_tr, x_te_noisy, y_te)

    # 2) Spectral (V69)
    print("\n[V75] Training Spectral Expert (V69)...")
    acc_f, t_f_tr, t_f_inf, logp_f = run_v69(x_tr_noisy, y_tr, x_te_noisy, y_te)

    # 3) Ensemble (V73)
    print("\n[V75] Training Ensemble Expert (V73)...")
    acc_e, t_e_tr, t_e_inf, logp_e = run_v73(x_tr_noisy, y_tr, x_te_noisy, y_te)

    print("\n[V75] Fusing experts (equal weights)...")
    logp_total = logp_s + logp_f + logp_e
    y_pred = np.argmax(logp_total, axis=1)
    acc_total = accuracy_score(y_te, y_pred) * 100.0

    total_train_time = t_s_tr + t_f_tr + t_e_tr
    total_infer_time = t_s_inf + t_f_inf + t_e_inf

    print("\n======================================================================")
    print(f"{'Model':<20} | {'Type':<20} | {'Accuracy':<10}")
    print("----------------------------------------------------------------------")
    print(f"{'V67 (Spatial)':<20} | {'Single':<20} | {acc_s:6.2f}%")
    print(f"{'V69 (Spectral)':<20} | {'Single':<20} | {acc_f:6.2f}%")
    print(f"{'V73 (Ensemble)':<20} | {'Single':<20} | {acc_e:6.2f}%")
    print("----------------------------------------------------------------------")
    print(f"{'V75 (Fusion)':<20} | {'Spatial+Spec+Ens':<20} | {acc_total:6.2f}%")
    print("======================================================================")
    print(f"[V75] Total train time (3 experts) = {total_train_time:.1f}s")
    print(f"[V75] Total infer time (3 experts) = {total_infer_time:.1f}s")

    return acc_total


# ============================================================
# 命令行入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="CIFAR-10 Generative Baselines under Extreme Noise (sigma=3.0)"
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="V67",
        choices=["V66", "V67", "V69", "V73", "V75"],
        help="选择要运行的变体：V66 / V67 / V69 / V73 / V75",
    )
    args = parser.parse_args()

    print(f"[Data] Loading CIFAR-10 and adding Gaussian noise (sigma={NOISE_SIGMA})...")
    x_tr_noisy, y_tr, x_te_noisy, y_te = load_cifar10_noisy(
        sigma=NOISE_SIGMA, seed=SEED
    )

    if args.variant == "V66":
        run_v66(x_tr_noisy, y_tr, x_te_noisy, y_te)
    elif args.variant == "V67":
        run_v67(x_tr_noisy, y_tr, x_te_noisy, y_te)
    elif args.variant == "V69":
        run_v69(x_tr_noisy, y_tr, x_te_noisy, y_te)
    elif args.variant == "V73":
        run_v73(x_tr_noisy, y_tr, x_te_noisy, y_te)
    elif args.variant == "V75":
        run_v75(x_tr_noisy, y_tr, x_te_noisy, y_te)
    else:
        raise ValueError(f"Unknown variant: {args.variant}")


if __name__ == "__main__":
    main()
