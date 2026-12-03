# Random Forest Experiment (Programming for AI, Midterm Q2)

Experiments on **Heart Disease UCI (Cleveland)** and **Intel Image Classification** with scikit-learn:
1. test accuracy vs number of trees (1, 10, 50, 100, 300)
2. Decision Tree vs Random Forest (accuracy + training time)
3. Decision Tree vs Random Forest vs SVM

## Structure
```
src/        common.py, heart_experiments.py, intel_data.py, intel_experiments.py,
            intel_supplementary.py, make_report.py
datasets/   heart/ (processed.cleveland.data), intel/ (seg_train, seg_test), download_heart.sh
results/    CSV tables + intel_run_log.txt     plots/   PNG figures
report/     Random_Forest_Report.md            requirements.txt
```

## Setup
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
## Data
- **Heart:** `sh datasets/download_heart.sh` (UCI; checks SHA-256) or download `processed.cleveland.data` from https://archive.ics.uci.edu/dataset/45/heart+disease into `datasets/heart/`.
- **Intel:** download from https://www.kaggle.com/datasets/puneet6060/intel-image-classification (`kaggle datasets download -d puneet6060/intel-image-classification`) and unzip so that you have `datasets/intel/seg_train/seg_train/<class>/` and `datasets/intel/seg_test/seg_test/<class>/`. (`seg_pred` is not used.)

## Run (from the project root)
```bash
python src/heart_experiments.py       # ~1-2 min
python src/intel_experiments.py       # ~35-45 min on one CPU core (SVM ~2.5 min, forests ~4 min per seed)
python src/intel_supplementary.py     # ~3 min (single tree with all features ~45 s each)
python src/make_report.py             # regenerates report/Random_Forest_Report.md from results/*.csv
```
Accuracies are reproducible (fixed seeds, verified by re-running Heart). Training times depend on your machine.
The first Intel run caches 32x32 features in `datasets/intel/features_32.npz` (about 20 s).

## Upload to GitHub
```bash
git init && git add . && git commit -m "Random Forest experiments"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
`.gitignore` excludes the raw Intel images (about 280 MB); mention the Kaggle link in the report instead. Paste your repo URL into section 20 of the report (and re-run `make_report.py` after editing the text in that script, or edit the .md directly).
