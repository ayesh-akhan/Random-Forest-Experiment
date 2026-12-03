"""Heart Disease UCI (Cleveland) -- Experiments 1, 2 and 3.
Run:  python src/heart_experiments.py
"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from common import *

COLS = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach",
        "exang","oldpeak","slope","ca","thal","num"]
NUMERIC = ["age","trestbps","chol","thalach","oldpeak"]
CATEGORICAL = ["cp","restecg","slope","thal"]       # unordered codes -> one-hot for SVM
OTHER = ["sex","fbs","exang","ca"]                  # binary / small counts, used as-is

# ---------------------------------------------------------------- data
path = os.path.join(ROOT, "datasets", "heart", "processed.cleveland.data")
df = pd.read_csv(path, header=None, names=COLS, na_values="?")
print("shape:", df.shape); print("missing values per column:\n", df.isna().sum()[lambda s: s > 0])
y = (df["num"] > 0).astype(int)          # 0 = no disease, 1..4 = disease  -> binary
X = df.drop(columns="num")
print("class balance (0/1):", y.value_counts().to_dict())

# 80/20 stratified split; split BEFORE any imputation/scaling to avoid leakage
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print("train/test sizes:", len(Xtr), len(Xte))

def tree_prep():
    """Trees: only fill missing values (median/mode learned from TRAIN only)."""
    return SimpleImputer(strategy="most_frequent")   # ca and thal are discrete -> mode

def svm_prep():
    """SVM: impute, one-hot the categorical codes, standardise numeric columns."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ("oth", SimpleImputer(strategy="most_frequent"), OTHER)])

def make(model, prep): return Pipeline([("prep", prep), ("clf", model)])

def timed_acc(pipe, repeats=10):
    """Training time = mean of `repeats` fits (tiny data -> single fit is too noisy)."""
    times = []
    for _ in range(repeats):
        pipe, t = fit_timed(pipe, Xtr, ytr); times.append(t)
    return accuracy_score(yte, pipe.predict(Xte)), float(np.mean(times)), float(np.std(times))

# ------------------------------------------------ Experiment 1: n_estimators
rows = []
for n in N_TREES_GRID:
    acc, t, _ = timed_acc(make(RandomForestClassifier(n_estimators=n, random_state=SEED), tree_prep()), repeats=3)
    rows.append({"n_estimators": n, "test_accuracy": acc, "train_time_s": t})
exp1 = pd.DataFrame(rows); exp1.to_csv(f"{RESULTS}/heart_exp1_fixed_seed.csv", index=False)
print("\nExperiment 1 (random_state=42):\n", exp1.round(4))

# Stability check: the test set has only 61 rows, so one seed is noisy.
# Repeat with 20 different forest seeds (same split) and report mean +- std.
seeds = list(range(20)); acc_mat = np.zeros((len(seeds), len(N_TREES_GRID)))
for i, s in enumerate(seeds):
    for j, n in enumerate(N_TREES_GRID):
        p = make(RandomForestClassifier(n_estimators=n, random_state=s), tree_prep()).fit(Xtr, ytr)
        acc_mat[i, j] = accuracy_score(yte, p.predict(Xte))
stab = pd.DataFrame({"n_estimators": N_TREES_GRID, "mean_acc": acc_mat.mean(0),
                     "std_acc": acc_mat.std(0), "min_acc": acc_mat.min(0), "max_acc": acc_mat.max(0)})
stab.to_csv(f"{RESULTS}/heart_exp1_stability_20seeds.csv", index=False)
print("\nExperiment 1 stability (20 seeds):\n", stab.round(4))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(exp1.n_estimators, exp1.test_accuracy, "o-"); ax[0].set_xscale("log")
ax[0].set_title("Heart: test accuracy vs trees (random_state=42)")
ax[1].errorbar(stab.n_estimators, stab.mean_acc, yerr=stab.std_acc, fmt="o-", capsize=4)
ax[1].set_xscale("log"); ax[1].set_title("Heart: mean ± std over 20 seeds")
for a in ax: a.set_xlabel("n_estimators (log scale)"); a.set_ylabel("test accuracy"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{PLOTS}/heart_exp1_trees_vs_accuracy.png", dpi=150); plt.close()

# ------------------------------------------------ Experiment 2 + 3
models = {
  "Decision Tree": make(DecisionTreeClassifier(random_state=SEED), tree_prep()),
  "Random Forest": make(RandomForestClassifier(random_state=SEED), tree_prep()),   # default n_estimators=100
  "SVM (RBF)":     make(SVC(random_state=SEED), svm_prep()),
}
rows = []
for name, pipe in models.items():
    acc, t, sd = timed_acc(pipe, repeats=10)
    rows.append({"model": name, "test_accuracy": acc, "train_time_s_mean": t, "train_time_s_std": sd})
exp23 = pd.DataFrame(rows); exp23.to_csv(f"{RESULTS}/heart_exp2_exp3_comparison.csv", index=False)
print("\nExperiments 2 & 3:\n", exp23.round(5))

# DT vs RF vs SVM over 20 different train/test splits -> robustness of the comparison
rep = {k: [] for k in models}
for s in range(20):
    a, b, c, d = train_test_split(X, y, test_size=0.2, stratify=y, random_state=s)
    for name, pipe in models.items():
        rep[name].append(accuracy_score(d, pipe.fit(a, c).predict(b)))
rep_df = pd.DataFrame({"model": list(rep), "mean_acc_20_splits": [np.mean(v) for v in rep.values()],
                       "std_acc_20_splits": [np.std(v) for v in rep.values()]})
rep_df.to_csv(f"{RESULTS}/heart_exp3_20_random_splits.csv", index=False)
print("\n20 random splits:\n", rep_df.round(4))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(exp23.model, exp23.test_accuracy, color=["#c44", "#4a4", "#46c"]); ax[0].set_ylim(0.5, 1)
ax[0].set_title("Heart: test accuracy (seed-42 split)"); ax[0].set_ylabel("accuracy")
ax[1].bar(exp23.model, exp23.train_time_s_mean, color=["#c44", "#4a4", "#46c"]); ax[1].set_yscale("log")
ax[1].set_title("Heart: training time (log scale)"); ax[1].set_ylabel("seconds")
for a in ax: a.tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.savefig(f"{PLOTS}/heart_exp2_exp3_comparison.png", dpi=150); plt.close()
