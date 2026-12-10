#!/bin/bash
# Grid over the contrastive margin (m) and lambda on the UNSW clean dataset.
# Run from the repo root, inside the container:
#   bash reproduction/scripts/run_grid_m_lambda.sh
#
# Safety: the original reports/ folder is backed up first and restored at the
# end, so the results you already have are not changed. Each run's reports are
# copied to reports_grid/m<M>_lambda<L>/.

set -e

# ---- 1. What to run ---------------------------------------------------------
FAMILIES="Analysis Backdoor DoS Exploits Reconnaissance Shellcode"   # check the names with: ls data/bluehex_unswclean_*
NEW_LABEL=9                        # unswclean uses label 9

# m=10, lambda=0.1 is the run you already have, so it is not repeated here.
CONFIGS="10:0.01 10:1 5:0.1 20:0.1"   # format  m:lambda

# Every other flag must be the SAME as in your original unswclean command,
# so that only m and lambda change. Paste them here (without --data,
# --newfamily-label, --margin and --cae-lambda-1).
BASE_ARGS="--classifier mlp --mlp-retrain 0 \
  --mlp-hidden 100-30 --mlp-batch-size 32 --mlp-lr 0.001 --mlp-epochs 50 --mlp-dropout 0.2 \
  --cae-hidden 512-128-32 --cae-batch-size 64 --cae-lr 0.0001 --cae-epochs 250 \
  --similar-ratio 0.25 --display-interval 10 --mad-threshold 3.5 \
  --stage detect --pure-ae 0"

# ---- 2. Back up the existing reports ----------------------------------------
BACKUP="reports_backup_before_grid"
if [ ! -d "$BACKUP" ]; then
    cp -r reports "$BACKUP"
    echo "Backed up reports/ to $BACKUP/"
fi
mkdir -p logs reports_grid

# ---- 3. Run the grid --------------------------------------------------------
for cfg in $CONFIGS; do
    M=${cfg%%:*}
    L=${cfg##*:}
    OUT="reports_grid/m${M}_lambda${L}"
    mkdir -p "$OUT"

    for FAM in $FAMILIES; do
        DATA="bluehex_unswclean_${FAM}"
        echo "=== m=$M lambda=$L family=$FAM ==="

        python -u main.py --data "$DATA" --newfamily-label $NEW_LABEL \
            --margin "$M" --cae-lambda-1 "$L" $BASE_ARGS \
            2>&1 | tee "logs/grid_${DATA}_m${M}_lambda${L}.log" || true

        # keep this run's reports before the next run writes over them
        if [ -d "reports/$DATA" ]; then
            cp -r "reports/$DATA" "$OUT/"
        fi
    done
done

# ---- 4. Put the original reports back ---------------------------------------
rm -rf reports
cp -r "$BACKUP" reports
echo "Done. Grid results are in reports_grid/, original reports/ restored."
