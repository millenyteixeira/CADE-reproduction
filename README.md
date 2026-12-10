# CADE reproduction

Reproduction of CADE (Yang et al., USENIX Security 2021) on Drebin and IDS2018, and the same method applied to UNSW-NB15. Original code: https://github.com/whyisyoung/CADE

## [reproduction/](reproduction/)

- [Dockerfile](reproduction/Dockerfile) – Python 3.6 environment used to run the code
- [requirements-cade.txt](reproduction/requirements-cade.txt) – package versions
- [theoretical_interpretation_of_paper.md](reproduction/theoretical_interpretation_of_paper.md) – my notes on the paper

## [reproduction/scripts/](reproduction/scripts/)

- [make_unsw_dataset.py](reproduction/scripts/make_unsw_dataset.py) – converts UNSW-NB15 into CADE's format (modes: default, log, few, clean)
- [average_all_detection_results.py](reproduction/scripts/average_all_detection_results.py) – average precision / recall / F1 over all left-out classes
- [threshold_analysis.py](reproduction/scripts/threshold_analysis.py) – threshold sweep and missed samples
- [full_report.py](reproduction/scripts/full_report.py) – one table with all metrics for every experiment
- [run_grid_m_lambda.sh](reproduction/scripts/run_grid_m_lambda.sh) – runs CADE on UNSW with other values of m and λ
- [distance_ratio.py](reproduction/scripts/distance_ratio.py) – how far the new family is from the known classes
- [evaluate_explanation_by_distance.py](reproduction/scripts/evaluate_explanation_by_distance.py) – explanation module, adapted to UNSW

## [reproduction/results/](reproduction/results/)

- [paper_datasets/](reproduction/results/paper_datasets/) – detection and threshold results for Drebin and IDS2018
- [unsw/](reproduction/results/unsw/) – detection, threshold and distance-ratio results for each UNSW try
- [explanation/](reproduction/results/explanation/) – explanation results for Drebin FakeDoc and UNSW Worms
- [full_report.csv](reproduction/results/full_report.csv) – all metrics for every experiment
- [full_report_reports_grid.csv](reproduction/results/full_report_reports_grid.csv) – all metrics for the m / λ grid
