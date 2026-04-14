import os
import trimesh
import pickle
import numpy as np
from scipy.linalg import sqrtm
import scipy.linalg as linalg
from scipy.sparse.linalg import eigsh
import robust_laplacian
from scipy.linalg import eigh
import potpourri3d as pp3d
import matplotlib.pyplot as plt

#############################################################################
################## Point Cloud Processing & Data Generation #################
#############################################################################

# Add isotropic noise to all points
def add_isonoise(V, sigma = 0.0001, seed = 231299):
    rng = np.random.RandomState(seed)
    Vn = V + rng.normal(0, sigma, size = V.shape[0]*3).reshape(-1, 3)
    return Vn

# Add isotropic noise and generate num point clouds of varying size
def generate_iso_varying_size(V, min_size, max_size, main_folder, folder_name, subfolder_name, sigma = 0.0001, num = 1000, main_seed = 231299):
    if not os.path.exists(main_folder):
        print(f"Cannot find folder {main_folder}")
    folder = os.path.join(main_folder, folder_name)
    if not os.path.exists(folder):
        print(f"Creating folder {folder}")
        os.makedirs(folder)
    subfolder = os.path.join(folder, subfolder_name)
    if not os.path.exists(subfolder):
        print(f"Creating folder {subfolder}")
        os.makedirs(subfolder)
    rng = np.random.RandomState(main_seed)
    seeds = rng.randint(0, 100000, size=num)
    min_s = V.shape[0] - max_size
    max_s = V.shape[0] - min_size
    # sample num sizes from the range [min_size, max_size] 
    howmany = rng.randint(min_s, max_s + 1, size=num)
    for i in range(num):
        V_i = V.copy()
        np.random.seed(seeds[i])
        # remove randomly howmany[i] vertices from V_i
        V_i = V_i[np.random.choice(V_i.shape[0], int(len(V_i) - howmany[i]), replace=False)]
        Vn = add_isonoise(V_i, sigma = sigma, seed = seeds[i])
        np.save(os.path.join(subfolder, f"v_{i+1}.npy"), Vn)


#############################################################################
################################ Monitoring ################################# 
#############################################################################

def eval_neigM(V, n_eig, verbose = True):
    L, M = robust_laplacian.point_cloud_laplacian(np.array(V))
    _, evecs = eigsh(L, n_eig, M, sigma=1e-8)
    inp = evecs.T @ M @ evecs
    if verbose:
        print(f"Orthogonality wrt Manifold: {np.max(np.abs(inp - np.eye(n_eig)))}")
        if np.allclose(inp, np.eye(n_eig)):
            print("evecs are orthogonal wrt M")
        else:
            print("evecs are NOT orthogonal wrt M")
    Pk =  evecs @ evecs.T @ M @ V
    D = Pk - V
    nd = np.linalg.norm(D)
    if verbose:
        print(f"Frobenius norm of D: {nd} using neig: {n_eig}")
    return nd

def computeBtPC(x, return_d=False):
    solver = pp3d.PointCloudHeatSolver(x)
    nv = x.shape[0]
    ddd = np.zeros((nv, nv))
    for i in range(nv):
        distances = solver.compute_distance(i)
        ddd[i, :] = distances
    ddd = 0.5 * (ddd + ddd.T)
    row_means = np.mean(ddd, axis=1, keepdims=True)
    col_means = np.mean(ddd, axis=0, keepdims=True)
    grand_mean = np.mean(ddd)
    B = -0.5 * (ddd - row_means - col_means + grand_mean)
    return (B, ddd) if return_d else B

def soft_thresholding(x, threshold):
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)

def hard_thresholding(x, threshold):
    return x * (np.abs(x) > threshold)

def compute_stats(data, stat_type, sharp):
    if len(data.shape) == 1:
        data = data.reshape(1, -1)
    n = data.shape[1]
    if stat_type == "no-thr":
        return np.sum(data * data, axis = 1)
    c = np.sqrt(2*np.log(n)) if sharp else np.sqrt(2*np.log(n*np.log(n)**(-2)))
    if stat_type == "soft":
        thresholded = soft_thresholding(data, c)
    else:
        thresholded = hard_thresholding(data, c)
    return np.sum(thresholded * thresholded, axis = 1)

def matrix_power(A, power):
    eigv, eigvec = linalg.eigh(A)
    return eigvec @ np.diag(eigv**power) @ eigvec.T

def estimate_param(data):
    dm = np.mean(data, axis=0)
    dcov = np.cov(data, rowvar=False)
    sqrtcov = sqrtm(dcov)
    dinvs = matrix_power(sqrtcov, -1)
    return dm, dinvs

def estimate_param_alternative(data):
    dm = np.mean(data, axis=0)
    dcov = np.cov(data, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(dcov)
    eigvals = np.maximum(eigvals, 1e-10)
    dinvs = eigvecs @ np.diag(eigvals ** -0.5) @ eigvecs.T
    return dm, dinvs

def ic_finite_sample(data = None, data_path = '.', method = 'perm', n1 = 1000, n2 = 1000, n3 = 3000, nrep = 1000, alpha = 0.05, stat_type = 'no-thr', sharp = False, inner_boot = False, inner_rep = 1000, rob = False, seed = 1123):
    assert method in ['perm', 'boot'], "Method must be either 'perm' or 'boot'"
    if data is None:
        data = np.load(data_path)
    n = data.shape[0]
    assert n == n1 + n2 + n3, "Total number of observations must equal n1 + n2 + n3"

    q, arls = np.zeros(nrep), np.zeros(nrep)
    rng = np.random.default_rng(seed=seed)
    for rep in range(nrep):
        if method == 'perm':
            perm_indices = rng.permutation(n)
            data_perm = data[perm_indices]
        else:  # bootstrap
            boot_indices = rng.integers(0, n, size=n)
            data_perm = data[boot_indices]
        data1 = data_perm[:n1, :]
        remaining = data_perm[n1:, :]
        if rob:
            dm, dinvs = estimate_param_alternative(data1)
            rstd = np.real((remaining - dm) @ dinvs)
        else:
            dm, dinvs = estimate_param(data1)
            rstd = (remaining - dm) @ dinvs
        stats = compute_stats(data = rstd, stat_type = stat_type, sharp = sharp)
        q[rep] = np.quantile(stats[:n2], 1 - alpha)
        if inner_boot:
            boot_samples = rng.choice(stats[n2:], size=(inner_rep, n3), replace=True)
            nout = np.sum(boot_samples > q[rep], axis=1)
            arls[rep] = n3 / np.mean(nout) if np.mean(nout) > 0 else np.inf
        else:
            nout = np.sum(stats[n2:] > q[rep])
            arls[rep] = n3 / nout if nout > 0 else np.inf
    return q, arls

def oc_finite_sample(data_ic = None, data_oc = None, data_ic_path = '.', data_oc_path = '.', n1 = 1000, n2 = 1000, n3 = 3000, nrep = 1000, alpha = 0.05, stat_type = 'no-thr', sharp = False, rob = False, seed = 1123):
    if data_ic is None:
        data_ic = np.load(data_ic_path)
    if data_oc is None:
        data_oc = np.load(data_oc_path)
    n_ic = data_ic.shape[0]
    n_oc = data_oc.shape[0]
    assert n_ic >= n1 + n2, "Total number of IC observations must equal or exceed n1 + n2"
    assert n_oc == n3, "Total number of OC observations must equal n3"

    q, arls = np.zeros(nrep), np.zeros(nrep)
    rng = np.random.default_rng(seed=seed)
    for rep in range(nrep):
        perm_indices = rng.permutation(n_ic)[:n1 + n2]
        data_perm = data_ic[perm_indices]
        data1 = data_perm[:n1, :]
        remaining = data_perm[n1:, :]
        if rob:
            dm, dinvs = estimate_param_alternative(data1)
            rstd = np.real((remaining - dm) @ dinvs)
        else:
            dm, dinvs = estimate_param(data1)
            rstd = (remaining - dm) @ dinvs
        stats_ic = compute_stats(data = rstd, stat_type = stat_type, sharp = sharp)
        q[rep] = np.quantile(stats_ic, 1 - alpha)
        rstd_oc = (data_oc - dm) @ dinvs
        stats_oc = compute_stats(data = rstd_oc, stat_type = stat_type, sharp = sharp)
        nout = np.sum(stats_oc > q[rep])
        arls[rep] = n3 / nout if nout > 0 else np.inf
    return q, arls


# Helper functions for reading results

def load_method_data(folder, rank, init=0):
    """Load train, ic, valid data given a folder."""
    train = np.load(os.path.join(folder, 'train.npy'))[:, init:rank]   
    ic = np.load(os.path.join(folder, 'ic.npy'))[:, init:rank]
    path_valid = os.path.join(folder, 'valid.npy')
    if os.path.exists(path_valid):
        valid = np.load(path_valid)[:, init:rank]
        return np.vstack((train, ic, valid))
    return np.vstack((train, ic))

def compute_arl_ic(data, method, n1, n2, n3, nrep, stat_type, sharp, rob=False):
    """Compute ARL output."""
    _, arl_output = ic_finite_sample(
        data=data, method=method, n1=n1, n2=n2, n3=n3, 
        nrep=nrep, inner_boot=False, stat_type=stat_type, sharp=sharp, rob=rob
    )
    mean_arl = np.round(np.mean(arl_output), 2)
    std_arl = np.round(np.std(arl_output), 2)
    return mean_arl, std_arl

def compute_hm_rank(folder, level=0.95):
    """Compute rank for heat method."""
    with open(os.path.join(folder, 'train.pkl'), 'rb') as f:
        results = pickle.load(f)
    
    howmany_train = np.zeros(len(results))
    for i in range(len(results)):
        lam_i = np.clip(results[i], 0, None)
        cumsum = np.cumsum(lam_i / np.sum(lam_i))
        howmany_train[i] = np.argmax(cumsum >= level) + 1
    return int(np.max(np.quantile(howmany_train, [0.0, 0.25, 0.5, 0.75, 1.0])))

def compute_arl_oc(folder, labels, data_ic, rank, init, n1, n2, n3, nrep, stat_type, sharp, rob=False):
    """Compute ARL for labels."""
    results = {}
    for label in labels:
        data_oc = np.load(os.path.join(folder, f'{label}.npy'))[:,init:rank]
        _, arl_output = oc_finite_sample(data_ic=data_ic, data_oc=data_oc, n1=n1, n2=n2, n3=n3, 
            nrep=nrep, stat_type=stat_type, sharp=sharp, rob=rob)
        mean_arl = np.round(np.mean(arl_output), 2)
        std_arl = np.round(np.std(arl_output), 2)
        results[label] = (mean_arl, std_arl)
    return results

# Helper functions for case study

def ic_case_study(folder, n_train, rank, init, stat_type, sharp, alpha = 0.01, verbose = True):
    train = np.load(os.path.join(folder, 'train.npy'))[:n_train,init:rank]
    ic = np.load(os.path.join(folder, 'ic.npy'))[:,init:rank]
    dm, dinvs = estimate_param(train)
    dstd = (ic - dm) @ dinvs
    stats = compute_stats(data = dstd, stat_type = stat_type, sharp = sharp)
    limit = np.quantile(stats, 1 - alpha)
    if verbose:
        print(f'Rank: {rank}')
        print(f'Control Limit: {np.round(limit,5)}')
    results = {'stats': stats, 'limit': limit, 'dm': dm, 'dinvs': dinvs}
    return results

def oc_case_study(folder, n_train, rank, init, string, n, stat_type, sharp, mean_ic, invs_ic):
    subset_ic = np.load(os.path.join(folder, 'train.npy'))[n_train:,init:rank]
    oc_data = np.load(os.path.join(folder, f'{string}.npy'))[:,init:rank]
    online = np.vstack((subset_ic[:n,:], oc_data))
    online_std = (online - mean_ic) @ invs_ic
    stats_online = compute_stats(online_std, stat_type = stat_type, sharp = sharp)
    results = {'stats': stats_online}
    return results

def plot_chart(stats, limit):
    x = np.arange(1, len(stats) + 1)
    plt.figure(figsize=(10, 5.5))
    plt.axhline(
        y=limit,
        color='black',
        linestyle='--',
        linewidth=1,
        label=r'$h$',
        zorder=1
    )
    plt.plot(
        x, stats,
        marker='o',
        markersize=6,
        linestyle='-',
        color='black',
        label=r'$T_{H,c}$',
        linewidth=1,
        zorder=2
    )
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Control Statistic', fontsize=12)

    plt.grid(False)
    plt.xticks(x, fontsize=10)
    plt.gca().set_yticklabels([])
    plt.tick_params(direction='out', length=6, width=1.5)
    plt.legend(fontsize=11, loc='upper left', frameon=False)
    plt.tight_layout()
    return plt

