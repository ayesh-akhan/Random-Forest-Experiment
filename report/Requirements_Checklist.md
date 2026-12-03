# Question 2 requirement checklist (status as of the last run)
Legend: DONE = implemented and executed in this project; MANUAL = you must do it.

| Exam requirement | Status | Where |
|---|---|---|
| Part A: strength of individual trees explained, own words | DONE | Report s.4 |
| Part A: low correlation explained | DONE | Report s.4 |
| Part A: how each reduces generalization error / why many trees help | DONE | Report s.4 |
| Part B: Heart Disease UCI used, standard train/test split, preprocessing | DONE | `heart_experiments.py`, s.5, s.7 |
| Part B: Intel Image Classification used, split + preprocessing | DONE | `intel_data.py`, `intel_experiments.py`, s.6, s.7 |
| Exp 1: n_estimators 1,10,50,100,300, test accuracy plot, both datasets | DONE | `plots/*_exp1_*`, `results/*exp1*` |
| Exp 2: single DT vs RF default params, test accuracy and training time, both datasets | DONE | `results/*exp2_exp3*` |
| Exp 3: comparison with SVM and Decision Tree: experimental result and discussion | DONE | s.11, s.14 |
| Exp 3: overall framework | DONE | s.8 |
| Exp 3: end-to-end analysis | DONE | s.7-s.18 |
| Part C: summary of Breiman's ideas/claims | DONE | s.3 (checked against the paper text) |
| Part C: short dataset descriptions + preprocessing | DONE | s.5-s.7 |
| Part C: plots/tables | DONE | s.9-s.13, `plots/` |
| Discussion Q1 (trees vs accuracy/stability) | DONE | s.14 Q1 |
| Discussion Q2 (RF vs tree accuracy and time) | DONE | s.14 Q2 |
| Discussion Q3 (randomness and ensemble size) | DONE | s.14 Q3, s.15 |
| Link to GitHub repo + reproduction steps | MANUAL | Upload with README commands, paste your URL in report s.20 |
| Report submitted in the format your instructor wants (PDF/Word) | MANUAL | Convert `report/Random_Forest_Report.md` (e.g. open in Word/VS Code print to PDF) |
| Read Breiman's paper yourself before the viva | MANUAL | https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf |

Known caveats (stated in the report): Heart test set is small; Intel uses 32x32 pixels; Intel Exp 1 uses 3 seeds; times are from a single-core sandbox.
