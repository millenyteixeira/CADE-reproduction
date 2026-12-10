"""
threshold_analysis.py

Analyses CADE's drift detector from the per-sample reports it already writes,
so nothing has to be retrained.

(A) Threshold sweep
    For several values of the MAD threshold, count how many drift samples are
    caught and how many false alarms that costs.

(B) Missed cases
    List the drift samples that are NOT caught at a given threshold, and show
    which known family they are closest to in the latent space.

Input file (one per experiment, written by main.py):
    reports/<experiment>/intermediate/mlp_combined_classify_detect_results_m10.0_lambda0.1.csv
Its columns are:
    sample_idx, real_label, pred_label, closest_label,
    is_drift, pred_prob, min_distance, min_anomaly_score

Usage:
    python threshold_analysis.py drebin
    python threshold_analysis.py IDS
    python threshold_analysis.py unsw
    python threshold_analysis.py drebin 75    # 75 is the threshold used in part (B)

[ADDED] Results of the m/lambda grid (reports_grid/), e.g. m=5, lambda=0.1:
    python threshold_analysis.py unswclean 3.5 5 0.1 reports_grid
"""
import glob
import os
import sys
from collections import Counter

# Threshold values tested in the sweep.
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 1, 2, 3, 3.5, 5, 10, 20, 50, 75, 100, 150]
# The threshold used in the paper, used as the reference point.
PAPER_THRESHOLD = 3.5

# For each dataset: the experiment folders, and the label CADE gives the new family.
# For UNSW, every folder created by make_unsw_dataset.py is picked up
# (one per attack type held out); the new family is label 6.
EXPERIMENTS = {
    'drebin': ([f'drebin_new_{i}' for i in range(8)], 7),
    'IDS': (['IDS_new_SSH', 'IDS_new_Hulk', 'IDS_new_Infilteration'], 3),
    'unsw': (sorted(os.path.basename(p) for p in glob.glob('reports/bluehex_unsw_*')), 9),
    'unswlog': (sorted(os.path.basename(p) for p in glob.glob('reports/bluehex_unswlog_*')), 9),
    'unswfew': (sorted(os.path.basename(p) for p in glob.glob('reports/bluehex_unswfew_*')), 6),
    'unswclean': (sorted(os.path.basename(p) for p in glob.glob('reports/bluehex_unswclean_*')), 9),
}

# [ADDED] optional m, lambda and results folder (default: the paper setting in reports/)
MARGIN = float(sys.argv[3]) if len(sys.argv) > 5 else 10.0
CAE_LAMBDA = float(sys.argv[4]) if len(sys.argv) > 5 else 0.1
FOLDER = sys.argv[5].rstrip('/') if len(sys.argv) > 5 else 'reports'

REPORT = f'intermediate/mlp_combined_classify_detect_results_m{MARGIN}_lambda{CAE_LAMBDA}.csv'  # [CHANGED]


def find_report(name):  # [ADDED]
    """Path of one experiment's report. In the grid folder the same experiment
    sits in several subfolders, so take the first copy found."""
    if FOLDER == 'reports':
        return os.path.join('reports', name, REPORT)
    found = sorted(glob.glob(os.path.join(FOLDER, '*', name, REPORT)))
    return found[0] if found else ''


def read_samples(path):
    """Read one experiment's report.

    Returns one tuple per test sample: (real_label, closest_family, anomaly_score).
    """
    samples = []
    with open(path) as f:
        next(f)  # skip the header line
        for line in f:
            column = line.strip().split(',')
            real_label = int(column[1])
            closest_family = int(column[3])
            anomaly_score = float(column[7])
            samples.append((real_label, closest_family, anomaly_score))
    return samples


def count(samples, new_family, threshold):
    """Count true positives, false positives and false negatives.

    A sample is flagged as drift when its anomaly score is above the threshold.
    A sample really is drift when its real label is the new family.
    """
    true_positives = false_positives = false_negatives = 0
    for real_label, _, score in samples:
        flagged = score > threshold
        is_drift = real_label == new_family
        if flagged and is_drift:
            true_positives += 1
        elif flagged and not is_drift:
            false_positives += 1
        elif is_drift:  # drift, but not flagged
            false_negatives += 1
    return true_positives, false_positives, false_negatives


dataset = sys.argv[1]
baseline = float(sys.argv[2]) if len(sys.argv) > 2 else 3.5
experiments, new_family = EXPERIMENTS[dataset]
if FOLDER != 'reports':  # [ADDED] only the families that were run in the grid
    experiments = sorted({os.path.basename(p) for p in glob.glob(f'{FOLDER}/*/bluehex_{dataset}_*')})

# Load every experiment of this dataset.
data = {}
for name in experiments:
    path = find_report(name)  # [CHANGED]
    if os.path.exists(path):
        data[name] = read_samples(path)
    else:
        print(f'warning: no report for {name}, skipping it')

# ---------------------------------------------------------------- (A) sweep
def totals(threshold):
    """Add up the counts over every experiment of the dataset."""
    caught = false_alarms = missed = 0
    for samples in data.values():
        tp, fp, fn = count(samples, new_family, threshold)
        caught += tp
        false_alarms += fp
        missed += fn
    return caught, false_alarms, missed


# Reference point: the threshold used in the paper.
ref_caught, ref_alarms, _ = totals(PAPER_THRESHOLD)

print(f'(A) Threshold sweep - {dataset}, {len(data)} experiments, m={MARGIN}, lambda={CAE_LAMBDA}')  # [CHANGED]
print(f'    "extra" columns are compared with the paper threshold {PAPER_THRESHOLD}')
print('    F1 = 2*caught / (2*caught + false alarms + missed), all experiments together')  # [ADDED]
all_drift = sum(1 for samples in data.values() for real, _, _ in samples if real == new_family)  # [ADDED]
all_known = sum(len(samples) for samples in data.values()) - all_drift  # [ADDED]
print(f'    flag-everything baseline F1: {2 * all_drift / (2 * all_drift + all_known):.3f}')  # [ADDED]
print('threshold   caught   missed   false alarms   extra caught   extra false alarms      F1')  # [CHANGED]

for threshold in THRESHOLDS:
    caught, false_alarms, missed = totals(threshold)
    print(f'{threshold:>9}   {caught:>6}   {missed:>6}   {false_alarms:>12}'
          f'   {caught - ref_caught:>+12}   {false_alarms - ref_alarms:>+18}'
          f'   {2 * caught / (2 * caught + false_alarms + missed) if caught else 0:>5.3f}')  # [ADDED] F1

# --------------------------------------------------------- (B) missed cases
print()
print(f'(B) Drift samples missed at threshold {baseline}')

for name, samples in data.items():
    # Keep only the samples that really belong to the new family.
    drift = [(closest, score) for real, closest, score in samples if real == new_family]
    # Of those, the ones whose score was too low to be flagged.
    missed = [closest for closest, score in drift if score <= baseline]

    print(f'{name}: {len(missed)} missed out of {len(drift)}')
    if missed:
        # Which known family do the missed samples look like?
        for family, how_many in Counter(missed).most_common(3):
            print(f'    closest to family {family}: {how_many} samples')
