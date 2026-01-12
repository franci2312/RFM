import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import *

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    folder_data = 'data'
    method = 'perm'
    n1, n2 = 500, 1000
    n3_ic, n3_oc = 1000, 500
    stat_type = 'hard'
    sharp = False
    nrep = 1000
    labels = ['local',  'globaln', 'lack', 'excess']

    all_results = {}
    noise_levels = ['01', '03']
    noise_labels = {'01': '0.0001', '03': '0.0003'}
    ranks_rl = {'01': 91, '03': 121}
    print("\nTable 6: Aortic Valve")
    print("=" * 100)

    for noise_lev in noise_levels:
        all_results[noise_lev] = {}
        folder_rl = os.path.join(folder_data, 'valve', noise_lev, 'out-rl')
        data = load_method_data(folder_rl, rank=ranks_rl[noise_lev], init=1)
        mean_arl_rl, std_arl_rl = compute_arl_ic(data[:n1 + n2 + n3_ic, :], method, n1, n2, n3_ic, nrep, stat_type, sharp)
        oc_results_rl = compute_arl_oc(folder_rl, labels, data_ic=data[:n1 + n2, :], rank=ranks_rl[noise_lev], init=1,
                                    n1=n1, n2=n2, n3=n3_oc, nrep=nrep, stat_type=stat_type, sharp=sharp)
        all_results[noise_lev]['RFM-RL'] = {'IC': (mean_arl_rl, std_arl_rl), **oc_results_rl}

        folder_hm = os.path.join(folder_data, 'valve', noise_lev, 'out-heat')
        rank_hm = compute_hm_rank(folder_hm)
        data = load_method_data(folder_hm, rank=rank_hm, init=0)
        
        mean_arl_hm, std_arl_hm = compute_arl_ic(data[:n1 + n2 + n3_ic, :], method, n1, n2, n3_ic, nrep, stat_type, sharp)
        oc_results_hm = compute_arl_oc(folder_hm, labels, data_ic=data[:n1 + n2, :], rank=rank_hm, init=0, n1=n1, n2=n2, n3=n3_oc, nrep=nrep, stat_type=stat_type, sharp=sharp)
        all_results[noise_lev]['RFM-HM'] = {'IC': (mean_arl_hm, std_arl_hm), **oc_results_hm}

        
    column_labels = ['IC', 'local', 'globaln', 'lack', 'excess']
    column_names = ['IC', 'Local Roughness', 'Global Roughness', 'Lack', 'Excess']
        
    for noise_lev in noise_levels:
        sigma = noise_labels[noise_lev]
        for method_name in ['RFM-RL', 'RFM-HM']:
            line = f"{sigma:8s} & {method_name:8s}"
            for col_label in column_labels:
                mean_arl, std_arl = all_results[noise_lev][method_name][col_label]
                line += f" & {mean_arl:.2f} ({std_arl:.2f})"
            line += " \\\\"
            print(line)
        if noise_lev != noise_levels[-1]:  
            print("=" * 80)


