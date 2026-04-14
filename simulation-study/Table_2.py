import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import *

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    folder_data = 'data'
    method = 'perm'
    n1, n2, n3 = 500, 1000, 500
    stat_type = 'hard'
    sharp = False
    nrep = 1000
    
    # Labels for Table 2 - Global surface roughness (SNR levels)
    labels = ["gg200", "gg210", "gg220", "gg230", "gg240", "gg250"]
    
    all_results = {}
    
    print("\nTable 2: Global Surface Roughness")
    print("=" * 80)
    
    # ISOMAP, LLE, TSNE
    folder_benchmark = os.path.join(folder_data, 'bunny', 'out-benchmarks')
    for met in ['isomap', 'lle', 'tsne']:
        subfolder = os.path.join(folder_benchmark, met)
        data_ic = load_method_data(subfolder, rank=2, init=0)[:n1 + n2, :]
        all_results[met.upper()] = compute_arl_oc(
            subfolder, labels, data_ic, rank=2, init=0, 
            n1=n1, n2=n2, n3=n3, nrep=nrep, stat_type=stat_type, sharp=sharp
        )
    
    # GL
    subfolder_gl = os.path.join(folder_benchmark, 'gl')
    data_ic = load_method_data(subfolder_gl, rank=101, init=1)[:n1 + n2, :]
    all_results['GL'] = compute_arl_oc(
        subfolder_gl, labels, data_ic, rank=101, init=1,
        n1=n1, n2=n2, n3=n3, nrep=nrep, stat_type=stat_type, sharp=sharp
    )

    # HKS
    subfolder_hks = os.path.join(folder_benchmark, 'hks')
    data_ic = load_method_data(subfolder_hks, rank=100, init=0)[:n1 + n2, :]
    all_results['HKS'] = compute_arl_oc(
        subfolder_hks, labels, data_ic, rank=100, init=0,
        n1=n1, n2=n2, n3=n3, nrep=nrep, stat_type=stat_type, sharp=sharp, rob=True
    )
    
    # RFM-RL
    folder_rl = os.path.join(folder_data, 'bunny', 'out-rl')
    data_ic = load_method_data(folder_rl, rank=101, init=1)[:n1 + n2, :]
    all_results['RFM-RL'] = compute_arl_oc(
        folder_rl, labels, data_ic, rank=101, init=1,
        n1=n1, n2=n2, n3=n3, nrep=nrep, stat_type=stat_type, sharp=sharp
    )
    
    # RFM-HM
    folder_hm = os.path.join(folder_data, 'bunny', 'out-heat')
    rank_hm = compute_hm_rank(folder_hm)
    data_ic = load_method_data(folder_hm, rank=rank_hm, init=0)[:n1 + n2, :]
    all_results['RFM-HM'] = compute_arl_oc(
        folder_hm, labels, data_ic, rank=rank_hm, init=0,
        n1=n1, n2=n2, n3=n3, nrep=nrep, stat_type=stat_type, sharp=sharp
    )
    
    # Print table
    for method_name in ['ISOMAP', 'LLE', 'TSNE', 'GL', 'HKS', 'RFM-RL', 'RFM-HM']:
        line = f"{method_name:10s}"
        for label in labels:
            mean_arl, std_arl = all_results[method_name][label]
            line += f" & {mean_arl:.2f} ({std_arl:.2f})"
        line += " \\\\"
        print(line)
