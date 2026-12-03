# Viva preparation: Question 2 (Random Forests)
Numbers quoted are from `results/*.csv` of this project. Re-check them there before the viva.

## A. Code walkthrough (what to say about each part)
- `common.py`: one global `SEED = 42`, the tree-count grid, and `fit_timed()` which times **only** `.fit()` with `time.perf_counter`.
- `heart_experiments.py`: loads the file with `na_values="?"`, makes `y = (num > 0)`, splits **first** (stratified 80/20), then builds `Pipeline`s so imputation/scaling are learned from training rows only (no leakage). Trees get only an imputer; the SVM gets imputer + one-hot (cp, restecg, slope, thal) + `StandardScaler` (numeric columns). Extra loops repeat Experiment 1 over 20 seeds and Experiment 3 over 20 splits because 61 test patients is noisy.
- `intel_data.py`: reads every JPEG, `.convert("RGB").resize((32,32))`, flattens to 3,072 values, divides by 255, caches to `.npz`.
- `intel_experiments.py`: uses the dataset's own train/test folders; Experiment 1 for seeds 42, 1, 2; Experiment 2/3 for DT, RF (100 trees), SVM (`make_pipeline(StandardScaler(), SVC())`); saves tables, bar charts, confusion matrices.
- `intel_supplementary.py`: shows a single tree with `max_features='sqrt'` is about 50x faster than the default tree.
- `make_report.py`: builds the report from the CSVs so text and tables agree.

**How to justify the choices:** fixed seed = reproducibility; split before preprocessing = no leakage; scaling only for SVM because distance/kernel models depend on feature scale and trees do not; 32x32 colour pixels = feasible on one CPU while keeping colour; multi-seed repeats = a single run on 61 patients can mislead; defaults used because the exam asked for default parameters.

## B. Questions and answers
**Decision trees**
1. *What is a decision tree?* A model that repeatedly splits the data on a feature threshold, choosing splits that make the child groups purer (Gini or entropy), until leaves are pure or a stopping rule applies.
2. *Why does one tree overfit?* Fully grown, it can memorise training data: on Intel the default tree reached 99.9% training accuracy but 44.6% test accuracy.
3. *Why is a tree high-variance?* A small change in the data can change an early split and therefore the whole tree.

**Random forests / bootstrap / feature randomness**
4. *What is a random forest?* Many trees, each grown on a bootstrap sample with random feature subsets at each split; classification by majority vote (Breiman: tree classifiers h(x,Θk), Θk iid, unit votes).
5. *What is bootstrap sampling?* Drawing n rows with replacement from n rows; each tree sees about 63% distinct rows, so trees differ.
6. *What is feature randomness?* At each split only a random subset of features is considered (scikit-learn classifier default: sqrt of the number of features). It de-correlates trees.
7. *Why not just use bagging?* Bagged trees still often pick the same strong features and stay correlated; random features reduce that correlation further.
8. *Do more trees overfit?* Breiman's Theorem 1.2: the generalization error converges to a limit as trees are added, so adding trees does not cause overfitting. My results: accuracy rose and plateaued, never fell, up to 300 trees.
9. *What is out-of-bag error?* Each tree leaves out about 37% of rows; predicting those rows with the trees that did not see them gives an error estimate without a separate test set (used in the paper; I used a held-out test set instead).

**Ensembles, strength, correlation, generalization**
10. *What is ensemble learning?* Combining several models so the combination beats the individuals.
11. *Define strength.* The expected margin of the forest, s = E[mr(X,Y)], where the margin is the vote share of the correct class minus the largest vote share of any wrong class.
12. *Define correlation (in the paper).* The mean correlation rho-bar between the trees' raw margin functions: do they make the same mistakes?
13. *State Breiman's bound.* PE* <= rho-bar (1 - s^2) / s^2 (Theorem 2.3, assuming s > 0). Lower correlation or higher strength lowers the bound. Breiman says the bound is likely loose; its value is showing the two ingredients.
14. *What if trees are highly correlated?* rho-bar near 1: many trees behave like one, so no variance reduction.
15. *What if trees are very random but weak?* Strength drops; the bound grows. Randomness must be balanced against strength.
16. *What is generalization error?* The probability of misclassifying new data from the same distribution, PE* = P(mg < 0).
17. *Why does combining many trees improve stability?* Averaging noisy independent-ish votes reduces variance. My 20-seed Heart runs: std of accuracy 0.068 (1 tree) to 0.013 (300 trees).

**Experiments**
18. *Why did you binarise the Heart target?* num = 0 vs 1-4 is the standard presence/absence task; the multi-class labels are very unbalanced.
19. *Why split before imputing/scaling?* Otherwise test-set statistics leak into training (data leakage).
20. *Why stratified split?* Keeps the class ratio equal in train and test; important for only 61 test rows.
21. *How did you prepare images?* Resize to 32x32 RGB, flatten to 3,072 numbers in [0,1]. Models need fixed-length vectors; raw 150x150x3 = 67,500 features was too heavy for one core. Limitation: loses detail, so accuracies are modest (RF 0.601, SVM 0.648).
22. *Why scale for SVM but not trees?* SVM uses distances/dot products so large-valued features dominate; trees compare one feature to a threshold, so scale does not matter.
23. *What does accuracy hide?* Class-wise errors; I added confusion matrices (sea is confused with glacier/mountain). Accuracy is acceptable here because classes are fairly balanced.
24. *How did you measure training time and what are its limits?* Wall-clock time of `.fit()`; Heart averaged over 10 fits, Intel measured once; single-core sandbox, so compare ratios, not absolute seconds.
25. *RF vs tree results?* Heart 0.885 vs 0.738 (20-split means 0.810 vs 0.720); Intel 0.601 vs 0.446.
26. *Why was the Intel forest about as fast to train as one tree (51.6 s vs 46.7 s)?* The default tree scans all 3,072 features per split; the forest scans about 55. Supplementary test: a single tree with max_features='sqrt' took 0.9 s vs 44.8 s. It is a scikit-learn default effect, not a claim from the paper.
27. *Why did SVM beat RF on Intel but not clearly on Heart?* Intel: SVM 0.648 vs 0.601 (single run); smooth kernel on standardised pixels generalises better than axis-aligned splits on single pixels. Heart: 20-split means 0.830 vs 0.810 with std about 0.04, essentially close. I cannot claim a proven cause, only the measured gap.
28. *Strengths and limits of SVM?* Strong on clean scaled features, good generalization; needs scaling, slower on large data (153 s vs 52 s here), harder to interpret.
29. *Strengths and limits of RF?* Little tuning, robust, handles mixed features, feature importance; less accurate than CNNs on images, larger model, slower prediction than a single tree.
30. *What would you do with more time?* Tune hyperparameters (max_features, depth, C, gamma), use HOG/colour-histogram or CNN features, use cross-validation, more seeds for Intel.
31. *What are the weaknesses of your study?* 61-patient test set, 3 seeds on Intel, no tuning, raw low-resolution pixels. Say these before the examiner does.
32. *What is the single most important observation?* Accuracy rises quickly with the first few dozen trees and then plateaus, while seed-to-seed variability shrinks; extra trees then mainly cost time.
