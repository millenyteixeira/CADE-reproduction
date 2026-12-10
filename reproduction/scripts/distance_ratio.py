'''
How far is the held-out (new) family from the known classes in CADE's latent space?

For each experiment it reads CADE's own detection output
(reports/<exp>/intermediate/mlp_detect_results_all_m10.0_lambda0.1.csv), which has,
for every test sample, the distance to the closest class centroid (min_distance)
and the MAD anomaly score (min_anomaly_score). Nothing is retrained.

It prints:
    ratio         median distance of the new family / median distance of known samples
                  (about 1 = the new family looks like a known class, so CADE cannot see it)
    median score  median anomaly score of the new family (CADE flags it above 3.5)
    above T       share of new-family samples with a score above 3.5

Run from the repo root (pandas and numpy only, no cade import needed):
    python reproduction/scripts/distance_ratio.py | tee reproduction/results/unsw/distance_ratio.txt
'''

import numpy as np
import pandas as pd

MAD_THRESHOLD = 3.5

EXPERIMENTS = ['drebin_new_7'] + [f'bluehex_unswclean_{family}' for family in
               ['Analysis', 'Backdoor', 'DoS', 'Exploits', 'Fuzzers', 'Generic',
                'Reconnaissance', 'Shellcode', 'Worms']]

print(f'{"experiment":<34}{"ratio":>8}{"median score":>15}{"above T":>10}')

for exp in EXPERIMENTS:
    # CADE's detection output: one row per test sample
    results = pd.read_csv(f'reports/{exp}/intermediate/mlp_detect_results_all_m10.0_lambda0.1.csv')

    # true labels, to know which test samples belong to the held-out family
    y_test = np.load(f'data/{exp}.npz')['y_test']
    is_new = y_test[results.sample_idx.values] == y_test.max()   # held-out family = highest label

    known_distance = results[~is_new].min_distance.median()
    new_distance = results[is_new].min_distance.median()
    new_scores = results[is_new].min_anomaly_score

    ratio = new_distance / known_distance
    above = (new_scores > MAD_THRESHOLD).mean()

    print(f'{exp:<34}{ratio:>8.1f}{new_scores.median():>15.2f}{above:>10.0%}')
