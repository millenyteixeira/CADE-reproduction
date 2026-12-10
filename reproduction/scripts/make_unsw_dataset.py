"""
make_unsw_dataset.py

Converts UNSW-NB15 into the .npz format CADE expects, building a concept drift
scenario: the model is trained on a set of known classes, and one attack
category is held out as the "new family" that only appears at test time.

The pre-processing follows the authors' IDS pipeline
(IDS_data_preprocess/clean_data.py and gen_IDS_data.py):
    1. drop rows with NaN / infinite values and exact duplicates
    2. split each known class 80% train / 20% test
    3. put the whole new family in the test set
    4. one-hot encode the categorical columns, fit on the training set only
    5. MinMax-scale the features to [0, 1], fit on the training set only
Differences from the original (UNSW is not CIC-IDS2018):
    - the UNSW CSVs have no timestamp, so the 80/20 split is random
      (the original sorts by time and splits without shuffling)
    - instead of keeping 10% of every class, we keep at most MAX_PER_CLASS
      samples of each known class, so training finishes in reasonable time
    - the UNSW CSVs have no port column, so there is no port-frequency feature

Input: the official CSV files, downloaded into a folder
    UNSW_NB15_training-set.csv
    UNSW_NB15_testing-set.csv

Output: data/bluehex_unsw_<family>.npz with four arrays
    X_train, y_train   training samples, known classes only
    X_test,  y_test    test samples, known classes + the new family

Label convention (same as drebin/IDS):
    known classes -> 0, 1, 2, ...   |   new family -> the next integer

The file name contains "bluehex" on purpose: in cade/data.py that is the only
branch that accepts an arbitrary new-family label, so no CADE code is modified.

Optional third argument, the mode:
    log  applies log(1 + x) to the numeric features before scaling.
         Many UNSW features (e.g. sbytes) have a few huge values, and MinMax
         alone squeezes almost every sample close to 0.
    few  uses fewer known classes: the four small attack classes (Analysis,
         Backdoor, Shellcode, Worms) are removed from training, and one of them
         is the new family. Tests whether those small, overlapping classes are
         what hides the new families.
    clean  also removes contradictory samples: rows whose features are exactly
         the same as a row with a different class (e.g. the same flow labelled
         both DoS and Exploits). No model can separate those, so they are label
         noise, not information.
The mode is added to the dataset name: bluehex_unsw<mode>_<family>.

Usage:
    python make_unsw_dataset.py unsw_csv
    python make_unsw_dataset.py unsw_csv Shellcode
    python make_unsw_dataset.py unsw_csv Shellcode log
    python make_unsw_dataset.py unsw_csv Shellcode few
    python make_unsw_dataset.py unsw_csv Shellcode clean
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# Columns that describe the flow with text values (e.g. proto = 'tcp').
CATEGORICAL = ['proto', 'service', 'state']
# Columns that are not features: an index, the binary label, the class name.
NOT_FEATURES = ['id', 'label', 'attack_cat']

# All classes in UNSW-NB15. Like the authors' setup (every Drebin family and
# every IDS attack is held out once), each attack category can be the new
# family; all the other classes are known. 'Normal' is never the new family
# (same as 'Benign' in IDS).
ALL_CLASSES = ['Normal', 'Generic', 'Exploits', 'Fuzzers', 'DoS', 'Reconnaissance',
               'Analysis', 'Backdoor', 'Shellcode', 'Worms']

# Keep at most this many samples of each known class (randomly chosen).
# The new family is always kept in full.
MAX_PER_CLASS = 5000

csv_folder = sys.argv[1]
new_family = sys.argv[2] if len(sys.argv) > 2 else 'Backdoor'
mode = sys.argv[3] if len(sys.argv) > 3 else ''   # '', 'log', 'few' or 'clean'
use_log = mode == 'log'

if mode == 'few':
    SMALL = ['Analysis', 'Backdoor', 'Shellcode', 'Worms']
    if new_family not in SMALL:
        sys.exit(f'in "few" mode the new family must be one of {SMALL}')
    KNOWN = [c for c in ALL_CLASSES if c not in SMALL]
else:
    if new_family not in ALL_CLASSES[1:]:
        sys.exit(f'new family must be one of {ALL_CLASSES[1:]}')
    KNOWN = [c for c in ALL_CLASSES if c != new_family]

# ------------------------------------------------------------------ load CSVs
frames = []
for name in ['UNSW_NB15_training-set.csv', 'UNSW_NB15_testing-set.csv']:
    path = os.path.join(csv_folder, name)
    if os.path.exists(path):
        frames.append(pd.read_csv(path))
if not frames:
    sys.exit(f'No UNSW CSV found in {csv_folder}')

table = pd.concat(frames, ignore_index=True)
table['attack_cat'] = table['attack_cat'].astype(str).str.strip()
print(f'Loaded {len(table)} rows')

# Keep only the known classes plus the new family.
table = table[table['attack_cat'].isin(KNOWN + [new_family])]

# ------------------------------------------------------------------- clean
# Same as clean_data.py: remove rows with missing/infinite values and exact
# duplicates ('id' is just a row number, so it is ignored when comparing rows).
table = table.replace([np.inf, -np.inf], np.nan).dropna()
table = table.drop_duplicates(subset=[c for c in table.columns if c != 'id'])
print(f'{len(table)} rows after removing NaN/inf and duplicates')

if mode == 'clean':
    # For each row, count how many different classes have exactly these features.
    feature_columns = [c for c in table.columns if c not in NOT_FEATURES]
    classes_per_row = table.groupby(feature_columns)['attack_cat'].transform('nunique')
    table = table[classes_per_row == 1]
    print(f'{len(table)} rows after removing contradictory samples')

# Cap the size of each known class so training stays fast.
parts = []
for name, group in table.groupby('attack_cat'):
    if name != new_family and len(group) > MAX_PER_CLASS:
        group = group.sample(MAX_PER_CLASS, random_state=42)
    parts.append(group)
table = pd.concat(parts, ignore_index=True)
print(table['attack_cat'].value_counts().to_string())

# --------------------------------------------------------------- build labels
# Known classes get 0..n-1, the new family gets the next integer.
label_of = {name: i for i, name in enumerate(KNOWN)}
NEW_FAMILY_LABEL = len(KNOWN)
label_of[new_family] = NEW_FAMILY_LABEL
y = table['attack_cat'].map(label_of).values
features = table.drop(columns=NOT_FEATURES)

# ---------------------------------------------------------------- make splits
# Training: 80% of each known class. Test: the other 20% plus the whole new
# family, which the model has never seen.
is_new = y == NEW_FAMILY_LABEL
F_train, F_known_test, y_train, y_known_test = train_test_split(
    features[~is_new], y[~is_new], test_size=0.2, stratify=y[~is_new], random_state=42)
F_test = pd.concat([F_known_test, features[is_new]])
y_test = np.concatenate([y_known_test, y[is_new]])

# ------------------------------------------------------------- build features
# Everything below is fitted on the training set only, then applied to the test
# set: at training time the test samples (and the new family) do not exist yet.
numeric = [c for c in features.columns if c not in CATEGORICAL]

# One-hot encoding: one 0/1 column per category value seen in training.
# A value that only appears in the test set becomes all zeros.
encoder = OneHotEncoder(handle_unknown='ignore')
encoder.fit(F_train[CATEGORICAL].astype(str))

# MinMax scaling: every numeric feature mapped to [0, 1] using training min/max.
scaler = MinMaxScaler()


def numeric_values(F):
    values = F[numeric].values.astype(np.float64)
    if use_log:
        # log(1 + x); negative values (there should be none) are set to 0 first
        values = np.log1p(np.clip(values, 0, None))
    return values


scaler.fit(numeric_values(F_train))


def to_matrix(F):
    one_hot = encoder.transform(F[CATEGORICAL].astype(str)).toarray()
    scaled = scaler.transform(numeric_values(F))
    return np.hstack([one_hot, scaled]).astype(np.float32)


X_train = to_matrix(F_train)
X_test = to_matrix(F_test)
print(f'{X_train.shape[1]} features ({len(numeric)} numeric + one-hot columns)')

# One file per new family, so different attack types don't overwrite each other.
dataset_name = f'bluehex_unsw{mode}_{new_family}'
os.makedirs('data', exist_ok=True)
output = f'data/{dataset_name}.npz'
np.savez_compressed(output, X_train=X_train, y_train=y_train,
                    X_test=X_test, y_test=y_test)

# Name of every column, in the same order as X (one-hot columns first, then
# numeric). The explanation evaluation uses it to print feature names.
if hasattr(encoder, 'get_feature_names_out'):   # newer scikit-learn
    one_hot_names = list(encoder.get_feature_names_out(CATEGORICAL))
else:                                           # scikit-learn 0.21 (Docker)
    one_hot_names = list(encoder.get_feature_names(CATEGORICAL))
with open(f'data/{dataset_name}_features.txt', 'w') as f:
    f.write('\n'.join(one_hot_names + numeric) + '\n')

print()
print(f'Saved {output}')
print(f'known classes: {KNOWN} -> labels 0..{len(KNOWN) - 1}')
print(f'new family:    {new_family} -> label {NEW_FAMILY_LABEL}')
print(f'X_train {X_train.shape}   X_test {X_test.shape}')
print(f'drift samples in the test set: {int(is_new.sum())}')
print()
print('Run CADE with (same hyperparameters as the authors\' run_ids_cade.sh):')
print(f'  python main.py --data {dataset_name} --newfamily-label {NEW_FAMILY_LABEL} \\')
print('    -c mlp --mlp-retrain 1 --mlp-hidden 30 --mlp-lr 0.001 \\')
print('    --mlp-batch-size 256 --mlp-epochs 30 --mlp-dropout 0.2 \\')
print('    --cae-hidden 64-32-16 --cae-lr 0.0001 --cae-batch-size 512 \\')
print('    --cae-lambda-1 1e-1 --similar-ratio 0.25 --margin 10.0 \\')
print('    --display-interval 10 --mad-threshold 3.5')
