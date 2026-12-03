"""Intel Image Classification -- Experiments 1, 2 and 3.
Run:  python src/intel_experiments.py        (about 15-25 min on 1 CPU core)
Split: the dataset's own seg_train (14,034 images) / seg_test (3,000 images).
Features: 32x32 RGB pixels flattened to 3,072 values in [0,1]."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix
from common import *
from intel_data import load_intel, CLASSES

Xtr, ytr, Xte, yte = load_intel(32)
print("train", Xtr.shape, "test", Xte.shape, "classes", CLASSES, flush=True)

# ------------------------------------------------ Experiment 1: n_estimators
SEEDS = [42, 1, 2]            # 42 = main curve; the others measure seed-to-seed stability
rows = []
for s in SEEDS:
    for n in N_TREES_GRID:
        m, t = fit_timed(RandomForestClassifier(n_estimators=n, random_state=s), Xtr, ytr)
        acc = accuracy_score(yte, m.predict(Xte))
        rows.append({"seed": s, "n_estimators": n, "test_accuracy": acc, "train_time_s": t})
        print(f"[exp1] seed={s} n={n} acc={acc:.4f} time={t:.1f}s", flush=True)
e1 = pd.DataFrame(rows); e1.to_csv(f"{RESULTS}/intel_exp1_all_seeds.csv", index=False)
main = e1[e1.seed == 42].drop(columns="seed"); main.to_csv(f"{RESULTS}/intel_exp1_fixed_seed.csv", index=False)
g = e1.groupby("n_estimators").test_accuracy.agg(["mean", "std", "min", "max"]).reset_index()
g.to_csv(f"{RESULTS}/intel_exp1_stability_3seeds.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(main.n_estimators, main.test_accuracy, "o-"); ax[0].set_title("Intel: test accuracy vs trees (random_state=42)")
ax[1].errorbar(g.n_estimators, g["mean"], yerr=g["std"], fmt="o-", capsize=4); ax[1].set_title("Intel: mean ± std over 3 seeds")
for a in ax: a.set_xscale("log"); a.set_xlabel("n_estimators (log scale)"); a.set_ylabel("test accuracy"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{PLOTS}/intel_exp1_trees_vs_accuracy.png", dpi=150); plt.close()

# ------------------------------------------------ Experiment 2 + 3
models = {
  "Decision Tree": DecisionTreeClassifier(random_state=SEED),
  "Random Forest": RandomForestClassifier(random_state=SEED),                     # default n_estimators=100
  "SVM (RBF)":     make_pipeline(StandardScaler(), SVC(random_state=SEED)),       # scaler fit on TRAIN only
}
rows, preds = [], {}
for name, m in models.items():
    m, t = fit_timed(m, Xtr, ytr)
    p = m.predict(Xte); preds[name] = p
    rows.append({"model": name, "test_accuracy": accuracy_score(yte, p), "train_time_s": t,
                 "train_accuracy": accuracy_score(ytr, m.predict(Xtr))})
    print(f"[exp2/3] {name}: {rows[-1]}", flush=True)
e23 = pd.DataFrame(rows); e23.to_csv(f"{RESULTS}/intel_exp2_exp3_comparison.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10, 4)); cols = ["#c44", "#4a4", "#46c"]
ax[0].bar(e23.model, e23.test_accuracy, color=cols); ax[0].set_ylim(0, 1); ax[0].set_title("Intel: test accuracy")
ax[1].bar(e23.model, e23.train_time_s, color=cols); ax[1].set_yscale("log"); ax[1].set_title("Intel: training time (s, log)")
for a in ax: a.tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.savefig(f"{PLOTS}/intel_exp2_exp3_comparison.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for a, (name, p) in zip(ax, preds.items()):
    cm = confusion_matrix(yte, p); a.imshow(cm, cmap="Blues"); a.set_title(name)
    a.set_xticks(range(6)); a.set_xticklabels(CLASSES, rotation=60); a.set_yticks(range(6)); a.set_yticklabels(CLASSES)
    for i in range(6):
        for j in range(6): a.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    a.set_xlabel("predicted"); a.set_ylabel("true")
plt.tight_layout(); plt.savefig(f"{PLOTS}/intel_confusion_matrices.png", dpi=150); plt.close()
print("DONE", flush=True)
