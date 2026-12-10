"""
full_report.py

One table with the full confusion counts for every experiment that has results:
CADE (reports/) and the vanilla autoencoder (pure_ae_reports/), every dataset,
every MAD threshold that was run.

For each result file main.py wrote,
    <folder>/<experiment>/dist_mlp_one_by_one_check_pr_value_m10.0_mad<T>_lambda0.1.csv
it reports two points of the inspection list (flagged samples sorted by distance):
    best  - the point with the best F1 (the paper's metric)
    all   - the whole list, i.e. every sample above the threshold T
            (with T = 0 that is every test sample)
and for each point: TP, FP, FN, TN, precision, recall, F1 and the false
positive rate (share of known samples flagged as drift).
It also gives the F1 of flagging every test sample, the trivial baseline.

Definitions (drift = the held-out new family):
    TP  drift sample flagged          FP  known sample flagged
    FN  drift sample not flagged      TN  known sample not flagged

Usage (from the repository root):
    python reproduction/scripts/full_report.py
Output: printed table + reproduction/results/full_report.csv

[ADDED] Grid over m and lambda: pass the folder with the grid results,
    python reproduction/scripts/full_report.py reports_grid
It reads every m/lambda file found under that folder (each one once) and
saves reproduction/results/full_report_<folder>.csv; the default run is unchanged.
"""
import csv
import glob
import os
import re
import sys  # [ADDED]

SAMPLES = 'intermediate/mlp_combined_classify_detect_results_m10.0_lambda0.1.csv'
OUTPUT = 'reproduction/results/full_report.csv'
GRID = sys.argv[1].rstrip('/') if len(sys.argv) > 1 else None  # [ADDED] optional grid folder
if GRID:  # [ADDED]
    OUTPUT = f'reproduction/results/full_report_{os.path.basename(GRID)}.csv'


def new_family_label(experiment):
    """Label CADE gives the held-out family in each dataset."""
    if experiment.startswith('drebin'):
        return 7
    if experiment.startswith('IDS'):
        return 3
    if experiment.startswith('bluehex_unswfew_'):
        return 6
    return 9  # the other UNSW variants


def count_test_set(path, new_family):
    """Return (number of drift samples, number of known samples) in the test set."""
    drift = known = 0
    with open(path) as f:
        next(f)  # skip the header line
        for line in f:
            if int(line.split(',')[1]) == new_family:
                drift += 1
            else:
                known += 1
    return drift, known


def read_inspection_list(path):
    """Return the running (TP, FP) after each inspected sample, and the best count."""
    running = []
    best_count = 0
    with open(path) as f:
        next(f)  # skip the header line
        for line in f:
            column = line.strip().split(',')
            if len(column) == 7:  # sample_idx, real, closest, TP, FP, precision, recall
                running.append((int(column[3]), int(column[4])))
            found = re.search(r'best inspection count: (\d+)', line)
            if found:
                best_count = int(found.group(1))
    return running, best_count


def metrics(tp, fp, drift, known):
    fn = drift - tp
    tn = known - fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / drift if drift else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    fpr = fp / known if known else 0.0
    return [tp, fp, fn, tn, round(100 * precision, 2), round(100 * recall, 2),
            round(100 * f1, 2), round(100 * fpr, 2)]


COUNTS = ['TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'F1', 'FPR']
header = (['method', 'experiment', 'm', 'lambda', 'threshold', 'drift', 'known', 'flag_all_F1', 'best_inspected']
          + [f'best_{c}' for c in COUNTS] + [f'all_{c}' for c in COUNTS])
table = []

def result_files(folder):  # [ADDED]
    """Result files to report: the paper setting (m=10, lambda=0.1) in a normal
    reports folder, or every m/lambda in a grid folder (each file only once,
    because the grid script copied some of them into several subfolders)."""
    if not GRID:
        return sorted(glob.glob(f'{folder}/*/dist_mlp_one_by_one_check_pr_value_m10.0_mad*_lambda0.1.csv'))
    seen, paths = set(), []
    for path in sorted(glob.glob(f'{folder}/**/dist_mlp_one_by_one_check_pr_value_*.csv', recursive=True)):
        key = (os.path.basename(os.path.dirname(path)), os.path.basename(path))
        if key not in seen:
            seen.add(key)
            paths.append(path)
    return paths


folders = [(GRID, 'CADE')] if GRID else [('reports', 'CADE'), ('pure_ae_reports', 'vanilla AE')]  # [ADDED]
for folder, method in folders:  # [CHANGED]
    for path in result_files(folder):  # [CHANGED]
        experiment = os.path.basename(os.path.dirname(path))
        samples_path = os.path.join(os.path.dirname(path), SAMPLES)  # [CHANGED]
        if not os.path.exists(samples_path):
            continue
        threshold = re.search(r'_mad([\d.]+)_', path).group(1)
        margin = re.search(r'_m([\d.]+)_mad', path).group(1)  # [ADDED]
        cae_lambda = re.search(r'_lambda([\d.]+)\.csv', path).group(1)  # [ADDED]

        drift, known = count_test_set(samples_path, new_family_label(experiment))
        share = drift / (drift + known)
        flag_all_f1 = round(100 * 2 * share / (1 + share), 2)

        running, best_count = read_inspection_list(path)
        best_tp, best_fp = running[best_count - 1] if best_count else (0, 0)
        all_tp, all_fp = running[-1] if running else (0, 0)

        table.append([method, experiment, margin, cae_lambda, threshold, drift, known, flag_all_f1, best_count]
                     + metrics(best_tp, best_fp, drift, known)
                     + metrics(all_tp, all_fp, drift, known))

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
with open(OUTPUT, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(table)

# Short printed version: the best point (paper's metric) with its counts.
print(f'{"method":<11}{"experiment":<34}{"m":>5}{"lambda":>7}{"T":>4}{"drift":>7}{"known":>7}'
      f'{"TP":>7}{"FP":>7}{"FN":>7}{"TN":>7}{"prec%":>7}{"rec%":>7}{"F1%":>7}{"FPR%":>7}{"flagall":>8}')
for row in table:
    method, experiment, margin, cae_lambda, threshold, drift, known, flag_all, _ = row[:9]  # [CHANGED]
    tp, fp, fn, tn, p, r, f1, fpr = row[9:17]  # [CHANGED]
    print(f'{method:<11}{experiment:<34}{margin:>5}{cae_lambda:>7}{threshold:>4}{drift:>7}{known:>7}'
          f'{tp:>7}{fp:>7}{fn:>7}{tn:>7}{p:>7}{r:>7}{f1:>7}{fpr:>7}{flag_all:>8}')
print()
print(f'Saved {len(table)} rows to {OUTPUT} (with the "all flagged" counts too)')
