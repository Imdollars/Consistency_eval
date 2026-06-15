# similarity_metrics.py

import numpy as np
from scipy.linalg import svd, eigh
from scipy.spatial.distance import cdist

# 可选：Optimal Transport 库
try:
    import ot  # POT
    HAS_OT = True
except ImportError:
    HAS_OT = False

# 可选：TDA 库（ripser）
try:
    from ripser import ripser
    HAS_RIPSER = True
except ImportError:
    HAS_RIPSER = False


# =========================================
# 1. SVD 子空间相似度（你已经在用的）
# =========================================
def svd_basis(X, k=32):
    X = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = svd(X, full_matrices=False)
    return Vt[:k]


def sim_svd(X1, X2, k=32):
    """子空间主角角度相似度（mean angle → [0,1]）"""
    A, B = svd_basis(X1, k), svd_basis(X2, k)
    UA, _ = np.linalg.qr(A.T)
    UB, _ = np.linalg.qr(B.T)
    M = UA.T @ UB
    sigma = np.linalg.svd(M, compute_uv=False)
    theta = np.arccos(np.clip(sigma, -1, 1))
    return 1 - np.mean(theta) / np.pi


# =========================================
# 2. Chamfer 距离相似度（你已经在用的）
# =========================================
def sim_chamfer(X1, X2):
    """双向 Chamfer 距离 → exp(-d) 作为相似度"""
    D = cdist(X1, X2, metric='euclidean')
    d12 = np.mean(np.min(D, axis=1))
    d21 = np.mean(np.min(D, axis=0))
    chamfer = d12 + d21
    return np.exp(-chamfer)


# =========================================
# 3. MMD 分布相似度（你已经在用的）
# =========================================
def _gaussian_kernel(a, b, sigma):
    return np.exp(-np.linalg.norm(a - b) ** 2 / (2 * sigma ** 2))


def sim_mmd(X1, X2, sigma=1.0):
    """Gaussian kernel MMD^2 → exp(-MMD^2)"""
    m, n = len(X1), len(X2)
    kxx = np.mean([[ _gaussian_kernel(x, y, sigma) for y in X1] for x in X1])
    kyy = np.mean([[ _gaussian_kernel(x, y, sigma) for y in X2] for x in X2])
    kxy = np.mean([[ _gaussian_kernel(x, y, sigma) for y in X2] for x in X1])
    mmd2 = kxx + kyy - 2 * kxy
    return np.exp(-mmd2)


# =========================================
# 4. Wasserstein / Earth Mover's Distance
# =========================================
def sim_wasserstein(X1, X2, p=2):
    """
    使用 POT 计算离散分布的 p-Wasserstein 距离，
    然后 sim = exp(-W_p)
    """
    if not HAS_OT:
        raise ImportError("sim_wasserstein 需要安装 POT: pip install pot")

    n, m = len(X1), len(X2)
    a = np.ones(n) / n
    b = np.ones(m) / m
    M = cdist(X1, X2, metric='euclidean') ** p  # cost matrix
    Wp = ot.emd2(a, b, M) ** (1.0 / p)
    return np.exp(-Wp)


# =========================================
# 5. Gromov-Wasserstein（结构对齐）
# =========================================
def sim_gromov_wasserstein(X1, X2, p=2):
    if not HAS_OT:
        return 0.0
    try:
        C1 = cdist(X1, X1) ** p
        C2 = cdist(X2, X2) ** p
        a = np.ones(len(X1)) / len(X1)
        b = np.ones(len(X2)) / len(X2)
        gw = ot.gromov.gromov_wasserstein2(
            C1, C2, a, b, loss_fun="square_loss"
        ) ** (1.0 / p)
        return np.exp(-gw)
    except Exception:
        return 0.0


# =========================================
# 6. 光谱 / 图拉普拉斯距离
# =========================================
def _knn_graph_laplacian(X, k=5, sigma=1.0):
    """
    构建 kNN 图的归一化 Laplacian
    """
    D = cdist(X, X, metric='euclidean')
    idx = np.argsort(D, axis=1)[:, 1:k+1]  # 跳过自身

    n = len(X)
    W = np.zeros((n, n))
    for i in range(n):
        for j in idx[i]:
            w = np.exp(-D[i, j] ** 2 / (2 * sigma ** 2))
            W[i, j] = w
            W[j, i] = w

    deg = np.sum(W, axis=1)
    Deg = np.diag(deg + 1e-8)
    L = Deg - W
    # 归一化 Laplacian: L_sym = D^{-1/2} L D^{-1/2}
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg + 1e-8))
    L_sym = D_inv_sqrt @ L @ D_inv_sqrt
    return L_sym


def sim_spectral(X1, X2, k_eig=10, k_graph=5, sigma=1.0):
    """Graph Laplacian spectral similarity with stability fixes"""

    # fallback condition — 不足以构成 meaningful 图结构
    if len(X1) < 3 or len(X2) < 3:
        return 0.5  # 中性分数，避免正/负偏置

    # 动态调整 kNN
    k1 = min(k_graph, len(X1) - 1)
    k2 = min(k_graph, len(X2) - 1)

    def build_laplacian(X, k):
        D = cdist(X, X)
        idx = np.argsort(D, axis=1)[:, 1:k+1]
        W = np.zeros_like(D)
        for i in range(len(X)):
            for j in idx[i]:
                w = np.exp(-D[i, j] ** 2 / (2 * sigma ** 2))
                W[i, j] = w
                W[j, i] = w
        deg = np.sum(W, axis=1)
        L = np.diag(deg + 1e-8) - W
        return L

    L1 = build_laplacian(X1, k1)
    L2 = build_laplacian(X2, k2)

    # Solving eigenvalues
    w1 = np.sort(eigh(L1, eigvals_only=True))
    w2 = np.sort(eigh(L2, eigvals_only=True))

    # 对齐维度：pad or truncate
    min_len = min(len(w1), len(w2), k_eig)
    w1 = w1[:min_len]
    w2 = w2[:min_len]
    if len(w1) == 0 or len(w2) == 0:
        return 0.5

    diff = np.linalg.norm(w1 - w2)
    return np.exp(-diff)



# =========================================
# 7. TDA：持久同调（粗略相似度）
# =========================================
def _persistent_diagram(X, maxdim=1):
    """
    使用 ripser 计算 Vietoris-Rips 复形的持久同调
    返回持久图（H0、H1）
    """
    if not HAS_RIPSER:
        raise ImportError("sim_tda 需要 ripser: pip install ripser")
    D = cdist(X, X, metric='euclidean')
    res = ripser(D, distance_matrix=True, maxdim=maxdim)
    return res["dgms"]  # list of diagrams per dimension


def _wasserstein_pd(dgm1, dgm2, p=1):
    """
    简单的持久图 Wasserstein 距离近似：
    这里只做一个非常粗糙的版本（等长截断 + Lp）
    更精细的可以用 gudhi / persim。
    """
    n = min(len(dgm1), len(dgm2))
    if n == 0:
        return 0.0
    d1 = dgm1[:n].reshape(n, -1)
    d2 = dgm2[:n].reshape(n, -1)
    return np.linalg.norm(d1 - d2, ord=p)


def sim_tda(X1, X2, maxdim=1, p=1):
    """
    基于持久同调的拓扑相似度：
    - 计算 H0 / H1 的持久图
    - 用简单 Wasserstein 距离做近似
    sim = exp(- (d_H0 + d_H1))
    """
    if not HAS_RIPSER:
        raise ImportError("sim_tda 需要 ripser: pip install ripser")

    dgms1 = _persistent_diagram(X1, maxdim=maxdim)
    dgms2 = _persistent_diagram(X2, maxdim=maxdim)

    d_total = 0.0
    for d in range(min(len(dgms1), len(dgms2))):
        d_total += _wasserstein_pd(dgms1[d], dgms2[d], p=p)

    return np.exp(-d_total)
