# Random Forests: Number of Trees, Decision Tree vs Random Forest, and SVM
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
- Library: scikit-learn 1.9.1; one global seed (42); identical train/test data for every model on a dataset.
- Accuracy is measured on the held-out test set only.
- Training time = wall-clock time of `.fit()` (`time.perf_counter`). Heart models are so fast that I report the mean of 10 fits; Intel models are timed once. Times are from a single-core sandbox; absolute values will differ on your machine, ratios should be similar.
- **Stability checks I added:** the Heart test set has only 61 patients (one patient = 1.6 percentage points), so I repeated Experiment 1 with 20 forest seeds and Experiment 3 with 20 random splits. For Intel, Experiment 1 was repeated with 3 seeds (the cost of one run is minutes).
- Models: DecisionTreeClassifier (defaults), RandomForestClassifier (defaults, so 100 trees), SVC (RBF kernel, C=1, gamma='scale').
- Code: `src/heart_experiments.py`, `src/intel_experiments.py`, `src/intel_supplementary.py`.

## 9. Experiment 1: number of trees
### Heart (seed 42, one run)
| n_estimators | test accuracy | train time (s) |
|---|---|---|
| 1.0 | 0.8033 | 0.011 |
| 10.0 | 0.8525 | 0.018 |
| 50.0 | 0.8852 | 0.056 |
| 100.0 | 0.8852 | 0.108 |
| 300.0 | 0.9180 | 0.317 |

### Heart (20 forest seeds, same split)
| n_estimators | mean_acc | std_acc | min_acc | max_acc |
|---|---|---|---|---|
| 1.0 | 0.7189 | 0.0680 | 0.5902 | 0.8525 |
| 10.0 | 0.8754 | 0.0382 | 0.8033 | 0.9508 |
| 50.0 | 0.8918 | 0.0183 | 0.8525 | 0.9344 |
| 100.0 | 0.8877 | 0.0158 | 0.8689 | 0.9180 |
| 300.0 | 0.8926 | 0.0132 | 0.8689 | 0.9180 |

![Heart trees vs accuracy](../plots/heart_exp1_trees_vs_accuracy.png)

### Intel (seed 42)
| n_estimators | test accuracy | train time (s) |
|---|---|---|
| 1.0 | 0.4183 | 0.5 |
| 10.0 | 0.5253 | 5.4 |
| 50.0 | 0.5863 | 26.0 |
| 100.0 | 0.6007 | 52.8 |
| 300.0 | 0.6167 | 156.1 |

### Intel (3 seeds)
| n_estimators | mean acc | std | min | max |
|---|---|---|---|---|
| 1.0 | 0.4086 | 0.0126 | 0.3943 | 0.4183 |
| 10.0 | 0.5293 | 0.0035 | 0.5253 | 0.5317 |
| 50.0 | 0.5879 | 0.0024 | 0.5863 | 0.5907 |
| 100.0 | 0.6048 | 0.0048 | 0.6007 | 0.6100 |
| 300.0 | 0.6139 | 0.0030 | 0.6107 | 0.6167 |

![Intel trees vs accuracy](../plots/intel_exp1_trees_vs_accuracy.png)

## 10. Experiment 2: Decision Tree vs Random Forest
### Heart
| model | test_accuracy | train_time_s_mean | train_time_s_std |
|---|---|---|---|
| Decision Tree | 0.7377 | 0.0118 | 0.0009 |
| Random Forest | 0.8852 | 0.1042 | 0.0017 |
| SVM (RBF) | 0.9180 | 0.0165 | 0.0017 |

### Intel
| model | test_accuracy | train_time_s | train_accuracy |
|---|---|---|---|
| Decision Tree | 0.4460 | 46.7 | 0.9993 |
| Random Forest | 0.6007 | 51.6 | 0.9991 |
| SVM (RBF) | 0.6483 | 153.1 | 0.7908 |

## 11. Experiment 3: Decision Tree vs Random Forest vs SVM
The tables above contain all three models (same split, same random seed). Extra Heart robustness check, mean over 20 random stratified splits:

| model | mean_acc_20_splits | std_acc_20_splits |
|---|---|---|
| Decision Tree | 0.7197 | 0.0505 |
| Random Forest | 0.8098 | 0.0372 |
| SVM (RBF) | 0.8303 | 0.0368 |

![Heart comparison](../plots/heart_exp2_exp3_comparison.png)
![Intel comparison](../plots/intel_exp2_exp3_comparison.png)
![Intel confusion matrices](../plots/intel_confusion_matrices.png)

## 12. Actual results tables
All tables come from `results/*.csv` (generated by the scripts; this report is generated by `src/make_report.py`).

## 13. Actual plots
See `plots/`: `heart_exp1_trees_vs_accuracy.png`, `intel_exp1_trees_vs_accuracy.png`, `heart_exp2_exp3_comparison.png`, `intel_exp2_exp3_comparison.png`, `intel_confusion_matrices.png`.

## 14. Detailed experimental discussion
**Q1. How does increasing the number of trees affect accuracy and stability?**
*Heart.* With the seed-42 forest, accuracy rose from 0.803 (1 tree) to 0.918 (300 trees). Because 61 test patients make a single run noisy, the 20-seed table is the better evidence: mean accuracy went from 0.719 (1 tree) to 0.875 (10 trees) and 0.893 (300 trees), while the standard deviation across seeds fell from 0.068 to 0.013. So more trees raised accuracy mainly at the start and made results much less dependent on the random seed.
*Intel.* Accuracy rose from 0.418 to 0.617 (seed 42). The 3-seed mean rose from 0.409 to 0.614; the seed-to-seed spread at 300 trees was 0.003 (std over only 3 seeds, so treat as indicative).
*Diminishing returns.* In both datasets most of the gain comes from the first ~10-50 trees. On Intel the gains were +0.121 (1 to 10), +0.059 (10 to 50), +0.017 (50 to 100) and +0.009 (100 to 300), while training time grows roughly linearly with the number of trees (about 156 s for 300 trees). On Heart the 20-seed mean is essentially flat from 50 trees on (0.892, 0.888, 0.893). Accuracy did not go down as trees were added, consistent with Breiman's convergence result, but I did not test this far beyond 300 trees.

**Q2. How does Random Forest compare to a single tree in accuracy and training time?**
*Accuracy.* Heart: 0.885 vs 0.738; over 20 random splits 0.810 vs 0.720. Intel: 0.601 vs 0.446. Both Intel models reach about 99.9% **training** accuracy, so the gap on test data is a variance (overfitting) difference, which averaging reduces.
*Training time.* On Heart the forest took 8.8x as long as one tree (0.104 s vs 0.012 s), much less than 100x, because each tree in the forest searches fewer features and the data are tiny (fixed overheads matter). On Intel the forest took 51.6 s versus 46.7 s for one tree, i.e. almost the same. Reason (tested in a supplementary run): scikit-learn's default tree searches all 3,072 features at every split, while the default forest searches about sqrt(3072) = 55. A single tree with `max_features='sqrt'` trained in 0.90 s (mean of 3 seeds) versus 44.8 s with all features, so random feature selection makes each tree roughly 50x cheaper. (This is a property of scikit-learn's defaults; it is not a claim made in Breiman's paper.) In that supplementary run the sqrt-feature single tree was less accurate (0.411 vs 0.443), which fits the paper's picture: randomising a tree lowers its strength, and the benefit appears only when many such trees are combined.

**Q3. What did I learn about randomness and ensemble size?**
Randomness (bootstrap samples + random features) makes trees differ; combining many different, reasonably strong trees cancels individual errors, which is why the forest beat the single tree in every comparison I ran. Ensemble size mostly buys stability: the spread across seeds shrank as trees increased, and accuracy plateaued, while cost kept growing. A practical choice is therefore a few hundred trees at most; beyond the plateau extra trees mainly cost time.

**SVM comparison.** Heart: SVM 0.918 (seed-42 split) vs RF 0.885, but over 20 splits the means were 0.830 vs 0.810 with std about 0.04 each, so the SVM and forest are close, and both clearly beat one tree. The SVM was also fast on this small data (0.017 s). Intel: SVM 0.648 > RF 0.601 > DT 0.446. The SVM took 153 s (about 3.0x the forest) and, unlike the trees, did not memorise the training set (train accuracy 0.791). In the confusion matrices (single run) the forest and SVM do best on forest and street and worst on sea and buildings; sea is most often confused with glacier and mountain. SVM needs scaling and, on large data, its training cost rises quickly with the number of samples; trees need no scaling, are fast to train in parallel and give feature importances, but on raw pixels they split on individual pixels, which is a weak representation.

## 15. Effect of randomness and ensemble size
Summarised in Q3. Additional evidence of randomness: with fixed data, changing only the forest seed changed Heart accuracy by up to 0.26 for one tree but only 0.05 for 300 trees (range over 20 seeds).

## 16. Accuracy and training-time analysis
| Dataset | Model | Test acc | Train time (s) |
|---|---|---|---|
| Heart | Decision Tree | 0.738 | 0.0118 |
| Heart | Random Forest | 0.885 | 0.1042 |
| Heart | SVM | 0.918 | 0.0165 |
| Intel | Decision Tree | 0.446 | 46.7 |
| Intel | Random Forest | 0.601 | 51.6 |
| Intel | SVM | 0.648 | 153.1 |

Supplementary single-tree check on Intel (mean of 3 seeds):

| model | test_accuracy | train_time_s |
|---|---|---|
| DT max_features='sqrt' | 0.4112 | 0.90 |
| DT max_features=None (default) | 0.4430 | 44.79 |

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
