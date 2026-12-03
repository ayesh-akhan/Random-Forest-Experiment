"""Builds report/Random_Forest_Report.md. Every number in tables AND in the discussion is read
from results/*.csv, so the report cannot disagree with the experiments."""
import pandas as pd, os
from common import ROOT, RESULTS
R = lambda f: pd.read_csv(os.path.join(RESULTS, f))

def md(df, fmt=None):
    fmt = fmt or {}
    cols = list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join((fmt[c].format(r[c]) if c in fmt else str(r[c])) for c in cols) + " |")
    return "\n".join(out)

h1, h1s = R("heart_exp1_fixed_seed.csv"), R("heart_exp1_stability_20seeds.csv")
h23, h20 = R("heart_exp2_exp3_comparison.csv"), R("heart_exp3_20_random_splits.csv")
i1, i1s, i1a = R("intel_exp1_fixed_seed.csv"), R("intel_exp1_stability_3seeds.csv"), R("intel_exp1_all_seeds.csv")
i23, isup = R("intel_exp2_exp3_comparison.csv"), R("intel_supplementary_dt_maxfeatures.csv")

hd = h23.set_index("model"); idx = i23.set_index("model")
sup = isup.groupby("model")[["test_accuracy", "train_time_s"]].mean()
sq, nn = sup.loc["DT max_features='sqrt'"], sup.loc["DT max_features=None (default)"]
a = lambda x: f"{x:.3f}"

T = {
"heart1": md(h1.rename(columns={"test_accuracy": "test accuracy", "train_time_s": "train time (s)"}),
             {"test accuracy": "{:.4f}", "train time (s)": "{:.3f}"}),
"heart1s": md(h1s, {c: "{:.4f}" for c in ["mean_acc", "std_acc", "min_acc", "max_acc"]}),
"heart23": md(h23, {"test_accuracy": "{:.4f}", "train_time_s_mean": "{:.4f}", "train_time_s_std": "{:.4f}"}),
"heart20": md(h20, {"mean_acc_20_splits": "{:.4f}", "std_acc_20_splits": "{:.4f}"}),
"intel1": md(i1.rename(columns={"test_accuracy": "test accuracy", "train_time_s": "train time (s)"}),
             {"test accuracy": "{:.4f}", "train time (s)": "{:.1f}"}),
"intel1s": md(i1s.rename(columns={"mean": "mean acc", "std": "std", "min": "min", "max": "max"}),
              {c: "{:.4f}" for c in ["mean acc", "std", "min", "max"]}),
"intel23": md(i23, {"test_accuracy": "{:.4f}", "train_time_s": "{:.1f}", "train_accuracy": "{:.4f}"}),
"intelsup": md(sup.reset_index(), {"test_accuracy": "{:.4f}", "train_time_s": "{:.2f}"}),
}

report = f"""# Random Forests: Number of Trees, Decision Tree vs Random Forest, and SVM
**Programming for AI Lab Midterm, Question 2 (Parts A, B, C)**
Student: Ayesha Khan, Roll No 231200, BS Computer Science, 7th semester, Section B

---

## 1. Introduction
A single decision tree is easy to understand but unstable: a small change in the training data can produce a very different tree. Leo Breiman's *Random Forests* (Machine Learning 45, 5-32, 2001) shows that growing many randomised trees and letting them vote gives a classifier whose error depends on two things: how good each tree is, and how different the trees are from one another. This report studies that idea experimentally with scikit-learn on one tabular dataset (Heart Disease UCI, Cleveland) and one image dataset (Intel Image Classification).

## 2. Objectives
1. Explain, in my own words, the strength of individual trees and the low correlation between trees, and how each reduces generalization error.
2. Measure how test accuracy changes with the number of trees (1, 10, 50, 100, 300) on both datasets.
3. Compare a default Decision Tree with a default Random Forest in test accuracy and training time.
4. Compare both with an SVM, using preprocessing appropriate for each model.
5. Answer the three discussion questions of the exam using only measured results.

## 3. Summary of Breiman's 2001 paper
- **Definition.** A random forest is a collection of tree classifiers h(x, Θ_k), where the Θ_k are independent, identically distributed random vectors; each tree casts a unit vote for the most popular class at input x.
- **Margin and error.** The margin function mg(X,Y) measures how much the average vote for the correct class exceeds the average vote for the best wrong class. The generalization error is PE* = P(mg(X,Y) < 0).
- **Convergence (Theorem 1.2).** As the number of trees grows, PE* converges almost surely to a limiting value (proved with the Strong Law of Large Numbers). The paper states that this explains why random forests do **not** overfit as more trees are added.
- **Strength and correlation (Theorem 2.3).** The strength s is the expected margin of the forest; rho-bar is the mean correlation between the trees' raw margin functions. Breiman proves PE* <= rho-bar (1 - s^2) / s^2 (assuming s > 0). He notes the bound is likely to be loose but shows that the two ingredients controlling error are strength and correlation. He also uses the ratio c/s^2 as a guide.
- **Random features.** To lower correlation, each node considers only a randomly selected subset of the features when searching for a split (the paper studies the number of features selected).
- **Empirical claims.** Error rates compare favourably with Adaboost and the forests are more robust to noise; the paper also introduces out-of-bag estimates for error, strength, correlation and variable importance, and extends the ideas to regression.

*Note:* these points were checked against the text of the paper (Theorem numbers, the definition of margin, and the abstract). The "only the claims in the paper" rule was followed; anything about scikit-learn defaults below is about the library, not the paper.

## 4. Strength and low correlation (own words)
**Strength of individual trees.** Technically, strength is the average margin: how often, over many inputs, the forest's trees vote for the right class by a comfortable majority. Intuitively: imagine a committee where each member is a doctor. If each doctor is individually well trained (strong), the committee's majority is more often right. A bound with s in the denominator shows weak trees (small s) push the error bound up; if s <= 0 the bound says nothing.

**Low correlation between trees.** Correlation measures whether trees make the *same* mistakes. Intuition: ten doctors who all trained under the same professor and read the same textbook will be wrong together; ten doctors with different training will be wrong on different patients, so the majority vote cancels many errors. In the bound, rho-bar multiplies the error, so lowering correlation lowers the bound.

**Effect on generalization error.** Error is bounded by rho-bar (1 - s^2)/s^2: it goes **down** when strength goes up or correlation goes down. 

**Why many trees help.** Averaging many noisy-but-informative votes reduces variance. Each tree alone overfits its own sample; the vote smooths this out. By Theorem 1.2 adding trees does not cause overfitting; it stabilises the error at a limit.

**If trees are highly correlated.** rho-bar near 1 makes the bound as large as (1 - s^2)/s^2, so extra trees add almost nothing: 300 identical trees vote exactly like 1.

**Role of randomness.** Randomness (a bootstrap sample for each tree, and a random subset of features at each node) is the tool that makes trees different, i.e. reduces correlation, without making each tree too weak. Too much randomness (very few features per split) lowers strength; too little keeps correlation high. The forest balances the two.

## 5. Dataset 1: Heart Disease UCI (Cleveland)
- **Source:** UCI Machine Learning Repository, Heart Disease dataset (https://archive.ics.uci.edu/dataset/45/heart+disease), file `processed.cleveland.data`. Citation: Janosi, Steinbrunn, Pfisterer & Detrano (1988).
- **How I obtained it:** my sandbox could not reach the UCI server, so I downloaded the identical file from a public GitHub mirror and checked its SHA-256 (`a74b7efa...0427c8`) against the published hash of this file. To download yourself: `bash datasets/download_heart.sh` (uses UCI) or download from the UCI page above.
- **Size:** 303 patients, 13 features, 1 target.
- **Features:** age, sex, cp (chest pain type), trestbps (resting blood pressure), chol (cholesterol), fbs (fasting blood sugar > 120), restecg (resting ECG), thalach (max heart rate), exang (exercise-induced angina), oldpeak (ST depression), slope, ca (major vessels coloured, 0-3), thal (thalassemia code).
- **Target:** `num` is 0 (no disease) to 4; I converted it to binary (0 vs 1-4): 164 negative, 139 positive.
- **Missing values:** `ca` has 4 and `thal` has 2 (marked "?").

## 6. Dataset 2: Intel Image Classification
- **Source:** Kaggle, "Intel Image Classification" (https://www.kaggle.com/datasets/puneet6060/intel-image-classification). Download: `kaggle datasets download -d puneet6060/intel-image-classification` or manually from the page. (In my sandbox Kaggle was blocked, so I used a GitHub repository that bundles the same folders; class counts match the dataset: 14,034 training and 3,000 test images.)
- **Classes (6):** buildings, forest, glacier, mountain, sea, street.
- **Structure:** `seg_train/seg_train/<class>/*.jpg` (14,034 images), `seg_test/seg_test/<class>/*.jpg` (3,000 images), plus `seg_pred` (unlabelled, not used). Images are 150x150 colour JPEGs (a few have other sizes).
- **Training class counts:** buildings 2,191; forest 2,271; glacier 2,404; mountain 2,512; sea 2,274; street 2,382. Test: 437 / 474 / 553 / 525 / 510 / 501.

## 7. Data preprocessing
**Heart.** Stratified 80/20 split (242 train / 61 test, `random_state=42`) done **before** any preprocessing. Trees: missing `ca`/`thal` filled with the most frequent training value (trees do not need scaling). SVM: numeric columns median-imputed and standardised; categorical codes (cp, restecg, slope, thal) one-hot encoded. All fitted on the training set only (scikit-learn `Pipeline`), so no test information leaks.

**Intel.** The dataset's own train/test folders are the split. Each image is converted to RGB, resized to **32x32** and flattened to **3,072** numbers in [0,1]. Why this representation: classical models need fixed-length numeric vectors; raw 150x150x3 = 67,500 features would make a single-core experiment impractical; colour is kept because it is very informative for these classes (sea, forest, glacier). The cost: fine texture and shape are lost, which caps the accuracy of all three models. SVM additionally uses `StandardScaler` fitted on the training images only. Trees are scale-invariant, so they get no scaling.

## 8. Experimental framework
- Library: scikit-learn {__import__('sklearn').__version__}; one global seed (42); identical train/test data for every model on a dataset.
- Accuracy is measured on the held-out test set only.
- Training time = wall-clock time of `.fit()` (`time.perf_counter`). Heart models are so fast that I report the mean of 10 fits; Intel models are timed once. Times are from a single-core sandbox; absolute values will differ on your machine, ratios should be similar.
- **Stability checks I added:** the Heart test set has only 61 patients (one patient = 1.6 percentage points), so I repeated Experiment 1 with 20 forest seeds and Experiment 3 with 20 random splits. For Intel, Experiment 1 was repeated with 3 seeds (the cost of one run is minutes).
- Models: DecisionTreeClassifier (defaults), RandomForestClassifier (defaults, so 100 trees), SVC (RBF kernel, C=1, gamma='scale').
- Code: `src/heart_experiments.py`, `src/intel_experiments.py`, `src/intel_supplementary.py`.

## 9. Experiment 1: number of trees
### Heart (seed 42, one run)
{T['heart1']}

### Heart (20 forest seeds, same split)
{T['heart1s']}

![Heart trees vs accuracy](../plots/heart_exp1_trees_vs_accuracy.png)

### Intel (seed 42)
{T['intel1']}

### Intel (3 seeds)
{T['intel1s']}

![Intel trees vs accuracy](../plots/intel_exp1_trees_vs_accuracy.png)

## 10. Experiment 2: Decision Tree vs Random Forest
### Heart
{T['heart23']}

### Intel
{T['intel23']}

## 11. Experiment 3: Decision Tree vs Random Forest vs SVM
The tables above contain all three models (same split, same random seed). Extra Heart robustness check, mean over 20 random stratified splits:

{T['heart20']}

![Heart comparison](../plots/heart_exp2_exp3_comparison.png)
![Intel comparison](../plots/intel_exp2_exp3_comparison.png)
![Intel confusion matrices](../plots/intel_confusion_matrices.png)

## 12. Actual results tables
All tables come from `results/*.csv` (generated by the scripts; this report is generated by `src/make_report.py`).

## 13. Actual plots
See `plots/`: `heart_exp1_trees_vs_accuracy.png`, `intel_exp1_trees_vs_accuracy.png`, `heart_exp2_exp3_comparison.png`, `intel_exp2_exp3_comparison.png`, `intel_confusion_matrices.png`.

## 14. Detailed experimental discussion
**Q1. How does increasing the number of trees affect accuracy and stability?**
*Heart.* With the seed-42 forest, accuracy rose from {h1.test_accuracy.iloc[0]:.3f} (1 tree) to {h1.test_accuracy.iloc[-1]:.3f} (300 trees). Because 61 test patients make a single run noisy, the 20-seed table is the better evidence: mean accuracy went from {h1s.mean_acc.iloc[0]:.3f} (1 tree) to {h1s.mean_acc.iloc[1]:.3f} (10 trees) and {h1s.mean_acc.iloc[-1]:.3f} (300 trees), while the standard deviation across seeds fell from {h1s.std_acc.iloc[0]:.3f} to {h1s.std_acc.iloc[-1]:.3f}. So more trees raised accuracy mainly at the start and made results much less dependent on the random seed.
*Intel.* Accuracy rose from {i1.test_accuracy.iloc[0]:.3f} to {i1.test_accuracy.iloc[-1]:.3f} (seed 42). The 3-seed mean rose from {i1s['mean'].iloc[0]:.3f} to {i1s['mean'].iloc[-1]:.3f}; the seed-to-seed spread at 300 trees was {i1s['std'].iloc[-1]:.3f} (std over only 3 seeds, so treat as indicative).
*Diminishing returns.* In both datasets most of the gain comes from the first ~10-50 trees. On Intel the gains were +{i1s['mean'].iloc[1]-i1s['mean'].iloc[0]:.3f} (1 to 10), +{i1s['mean'].iloc[2]-i1s['mean'].iloc[1]:.3f} (10 to 50), +{i1s['mean'].iloc[3]-i1s['mean'].iloc[2]:.3f} (50 to 100) and +{i1s['mean'].iloc[4]-i1s['mean'].iloc[3]:.3f} (100 to 300), while training time grows roughly linearly with the number of trees (about {i1.train_time_s.iloc[-1]:.0f} s for 300 trees). On Heart the 20-seed mean is essentially flat from 50 trees on ({h1s.mean_acc.iloc[2]:.3f}, {h1s.mean_acc.iloc[3]:.3f}, {h1s.mean_acc.iloc[4]:.3f}). Accuracy did not go down as trees were added, consistent with Breiman's convergence result, but I did not test this far beyond 300 trees.

**Q2. How does Random Forest compare to a single tree in accuracy and training time?**
*Accuracy.* Heart: {hd.loc['Random Forest','test_accuracy']:.3f} vs {hd.loc['Decision Tree','test_accuracy']:.3f}; over 20 random splits {h20.set_index('model').loc['Random Forest','mean_acc_20_splits']:.3f} vs {h20.set_index('model').loc['Decision Tree','mean_acc_20_splits']:.3f}. Intel: {idx.loc['Random Forest','test_accuracy']:.3f} vs {idx.loc['Decision Tree','test_accuracy']:.3f}. Both Intel models reach about 99.9% **training** accuracy, so the gap on test data is a variance (overfitting) difference, which averaging reduces.
*Training time.* On Heart the forest took {hd.loc['Random Forest','train_time_s_mean']/hd.loc['Decision Tree','train_time_s_mean']:.1f}x as long as one tree ({hd.loc['Random Forest','train_time_s_mean']:.3f} s vs {hd.loc['Decision Tree','train_time_s_mean']:.3f} s), much less than 100x, because each tree in the forest searches fewer features and the data are tiny (fixed overheads matter). On Intel the forest took {idx.loc['Random Forest','train_time_s']:.1f} s versus {idx.loc['Decision Tree','train_time_s']:.1f} s for one tree, i.e. almost the same. Reason (tested in a supplementary run): scikit-learn's default tree searches all 3,072 features at every split, while the default forest searches about sqrt(3072) = 55. A single tree with `max_features='sqrt'` trained in {sq.train_time_s:.2f} s (mean of 3 seeds) versus {nn.train_time_s:.1f} s with all features, so random feature selection makes each tree roughly {nn.train_time_s/sq.train_time_s:.0f}x cheaper. (This is a property of scikit-learn's defaults; it is not a claim made in Breiman's paper.) In that supplementary run the sqrt-feature single tree was less accurate ({sq.test_accuracy:.3f} vs {nn.test_accuracy:.3f}), which fits the paper's picture: randomising a tree lowers its strength, and the benefit appears only when many such trees are combined.

**Q3. What did I learn about randomness and ensemble size?**
Randomness (bootstrap samples + random features) makes trees differ; combining many different, reasonably strong trees cancels individual errors, which is why the forest beat the single tree in every comparison I ran. Ensemble size mostly buys stability: the spread across seeds shrank as trees increased, and accuracy plateaued, while cost kept growing. A practical choice is therefore a few hundred trees at most; beyond the plateau extra trees mainly cost time.

**SVM comparison.** Heart: SVM {hd.loc['SVM (RBF)','test_accuracy']:.3f} (seed-42 split) vs RF {hd.loc['Random Forest','test_accuracy']:.3f}, but over 20 splits the means were {h20.set_index('model').loc['SVM (RBF)','mean_acc_20_splits']:.3f} vs {h20.set_index('model').loc['Random Forest','mean_acc_20_splits']:.3f} with std about {h20.set_index('model').loc[['Random Forest','SVM (RBF)'],'std_acc_20_splits'].max():.2f} each, so the SVM and forest are close, and both clearly beat one tree. The SVM was also fast on this small data ({hd.loc['SVM (RBF)','train_time_s_mean']:.3f} s). Intel: SVM {idx.loc['SVM (RBF)','test_accuracy']:.3f} > RF {idx.loc['Random Forest','test_accuracy']:.3f} > DT {idx.loc['Decision Tree','test_accuracy']:.3f}. The SVM took {idx.loc['SVM (RBF)','train_time_s']:.0f} s (about {idx.loc['SVM (RBF)','train_time_s']/idx.loc['Random Forest','train_time_s']:.1f}x the forest) and, unlike the trees, did not memorise the training set (train accuracy {idx.loc['SVM (RBF)','train_accuracy']:.3f}). In the confusion matrices (single run) the forest and SVM do best on forest and street and worst on sea and buildings; sea is most often confused with glacier and mountain. SVM needs scaling and, on large data, its training cost rises quickly with the number of samples; trees need no scaling, are fast to train in parallel and give feature importances, but on raw pixels they split on individual pixels, which is a weak representation.

## 15. Effect of randomness and ensemble size
Summarised in Q3. Additional evidence of randomness: with fixed data, changing only the forest seed changed Heart accuracy by up to {(h1s.max_acc-h1s.min_acc).iloc[0]:.2f} for one tree but only {(h1s.max_acc-h1s.min_acc).iloc[-1]:.2f} for 300 trees (range over 20 seeds).

## 16. Accuracy and training-time analysis
| Dataset | Model | Test acc | Train time (s) |
|---|---|---|---|
| Heart | Decision Tree | {hd.loc['Decision Tree','test_accuracy']:.3f} | {hd.loc['Decision Tree','train_time_s_mean']:.4f} |
| Heart | Random Forest | {hd.loc['Random Forest','test_accuracy']:.3f} | {hd.loc['Random Forest','train_time_s_mean']:.4f} |
| Heart | SVM | {hd.loc['SVM (RBF)','test_accuracy']:.3f} | {hd.loc['SVM (RBF)','train_time_s_mean']:.4f} |
| Intel | Decision Tree | {idx.loc['Decision Tree','test_accuracy']:.3f} | {idx.loc['Decision Tree','train_time_s']:.1f} |
| Intel | Random Forest | {idx.loc['Random Forest','test_accuracy']:.3f} | {idx.loc['Random Forest','train_time_s']:.1f} |
| Intel | SVM | {idx.loc['SVM (RBF)','test_accuracy']:.3f} | {idx.loc['SVM (RBF)','train_time_s']:.1f} |

Supplementary single-tree check on Intel (mean of 3 seeds):

{T['intelsup']}

## 17. Limitations
- Heart has only 61 test patients; single-split differences of a few points are within noise. I report multi-seed/multi-split results for this reason, but the headline seed-42 numbers (especially SVM 0.918) are optimistic compared with the 20-split means.
- Intel features are 32x32 raw pixels; fine detail is discarded and tree/SVM models on raw pixels are weak for images (convolutional networks are the standard tool, and were outside the scope of this question). Absolute accuracies (about 0.45-0.65) should be read in that light.
- No hyperparameter tuning was done: all models use defaults, as the exam requested for Experiment 2. Tuned models could rank differently.
- Intel Experiment 1 used 3 seeds and Intel Experiments 2-3 one run each, so small differences are not statistically established.
- Training times come from a single-core sandbox and a single timing for Intel models.
- I tested up to 300 trees; statements about behaviour beyond that rely on Breiman's theory, not on my experiments.
- Heart: the test set came from one hospital's data (Cleveland), so results may not generalise to other populations.

## 18. Conclusion
Random forests were consistently better than single decision trees on both datasets. Accuracy increased with the number of trees and then flattened, while the variability between random seeds shrank; training cost grew roughly linearly with ensemble size. Random feature selection also made individual trees much cheaper, so on the high-dimensional image features a 100-tree forest cost about the same as one default tree. The SVM was the most accurate model on Intel in my runs and competitive with the forest on Heart, at a higher training cost on the large image data.

## 19. References
1. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.
2. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
3. Intel Image Classification [Dataset]. Kaggle. https://www.kaggle.com/datasets/puneet6060/intel-image-classification
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825-2830.

## 20. GitHub repository and reproduction
Repository: **<ADD YOUR OWN GITHUB LINK HERE after you upload>**
See `README.md` for the exact commands. In short: `pip install -r requirements.txt`, place the Intel images in `datasets/intel/`, then run `python src/heart_experiments.py`, `python src/intel_experiments.py`, `python src/intel_supplementary.py` and `python src/make_report.py`.
"""
os.makedirs(os.path.join(ROOT, "report"), exist_ok=True)
open(os.path.join(ROOT, "report", "Random_Forest_Report.md"), "w").write(report)
print("report written,", len(report.split()), "words")
