import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import *

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    folder_data = 'data'
    method = 'perm'
    n1, n2, n3 = 500, 1000, 1000
    stat_type = 'hard'
    sharp = False
    nrep = 1000
    
    print("\nTable 1: IC Performance")
    print("=" * 40)
    
    # ISOMAP, LLE, TSNE
    folder_benchmark = os.path.join(folder_data, 'bunny', 'out-benchmarks')
    for met in ['isomap', 'lle', 'tsne']:
        subfolder = os.path.join(folder_benchmark, met)
        data = load_method_data(subfolder, rank=2, init=0)[:n1 + n2 + n3, :]
        mean_arl, std_arl = compute_arl_ic(data, method, n1, n2, n3, nrep, stat_type, sharp)
        print(f"{met.upper():10s} & {mean_arl:.2f} ({std_arl:.2f}) \\\\")
    
    # GL
    subfolder_gl = os.path.join(folder_benchmark, 'gl')
    data = load_method_data(subfolder_gl, rank=101, init=1)[:n1 + n2 + n3, :]
    mean_arl, std_arl = compute_arl_ic(data, method, n1, n2, n3, nrep, stat_type, sharp)
    print(f"{'GL':10s} & {mean_arl:.2f} ({std_arl:.2f}) \\\\")

    # HKS
    subfolder_hks = os.path.join(folder_benchmark, 'hks')
    data = load_method_data(subfolder_hks, rank=100, init=0)[:n1 + n2 + n3, :]
    mean_arl, std_arl = compute_arl_ic(data, method, n1, n2, n3, nrep, stat_type, sharp, rob=True)
    print(f"{'HKS':10s} & {mean_arl:.2f} ({std_arl:.2f}) \\\\")
    
    # RFM-RL
    folder_rl = os.path.join(folder_data, 'bunny', 'out-rl')
    data = load_method_data(folder_rl, rank=101, init=1)[:n1 + n2 + n3, :]
    mean_arl, std_arl = compute_arl_ic(data, method, n1, n2, n3, nrep, stat_type, sharp)
    print(f"{'RFM-RL':10s} & {mean_arl:.2f} ({std_arl:.2f}) \\\\")
    
    # RFM-HM
    folder_hm = os.path.join(folder_data, 'bunny', 'out-heat')
    rank_hm = compute_hm_rank(folder_hm)
    data = load_method_data(folder_hm, rank=rank_hm, init=0)[:n1 + n2 + n3, :]
    mean_arl, std_arl = compute_arl_ic(data, method, n1, n2, n3, nrep, stat_type, sharp)
    print(f"{'RFM-HM':10s} & {mean_arl:.2f} ({std_arl:.2f}) \\\\")
