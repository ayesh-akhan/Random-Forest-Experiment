"""Supplementary check (not required by the paper): WHY is a 100-tree forest about as fast to train
as ONE default Decision Tree on Intel? Hypothesis: the default tree searches all 3,072 features at
every split, the default forest only sqrt(3072) ~ 55. We test it by giving a single tree max_features='sqrt'."""
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from common import *
from intel_data import load_intel
Xtr, ytr, Xte, yte = load_intel(32)
rows = []
for name, mf in [("DT max_features=None (default)", None), ("DT max_features='sqrt'", "sqrt")]:
    for s in [42, 1, 2]:
        m, t = fit_timed(DecisionTreeClassifier(max_features=mf, random_state=s), Xtr, ytr)
        rows.append({"model": name, "seed": s, "test_accuracy": accuracy_score(yte, m.predict(Xte)), "train_time_s": t})
df = pd.DataFrame(rows); df.to_csv(f"{RESULTS}/intel_supplementary_dt_maxfeatures.csv", index=False)
print(df.round(4)); print(df.groupby("model")[["test_accuracy", "train_time_s"]].mean().round(4))
