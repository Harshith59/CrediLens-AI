# Evaluation: IT / PROJECT Synthetic Model Comparison

**Reviewed:** 2026-11-27  
**Scope:** Review of the saved experiment only. No training was run and no production model, inference code, or artifact was changed.

## Summary

- **Best on this synthetic task:** Logistic Regression, when judged by training-fold CV and the held-out ROC-AUC: CV ROC-AUC **0.990 ± 0.011**, test ROC-AUC **0.993**, with test F1 **0.987**. Random Forest is close on test accuracy/F1 but has lower CV/test ROC-AUC. This is a ranking against generated labels, not a real-world model recommendation.
- **Overfitting:** Decision Tree has a substantial train/test ROC-AUC gap (**0.967 / 0.737**); Random Forest (**1.000 / 0.944**) and XGBoost (**0.998 / 0.934**) show smaller but notable gaps. Logistic Regression's gap is small (**0.996 / 0.993**). The four low-risk test examples make these estimates fragile.
- **Potential leakage:** No direct train/test contamination is evident in the experiment procedure: the target is excluded from features, preprocessing is inside each training-fold pipeline, and cross-validation uses only the training partition. However, the target is constructed from the same input features using a known formula and noise. The models are therefore learning the label-generation rule, not independently observed project outcomes. Choosing a model based on these repeatedly inspected holdout results would also introduce test-set selection bias.
- **Class imbalance:** The generated data has **381 high-risk (95.25%)** versus **19 low-risk** examples. The stratified test split has only **4 low-risk** records. An always-high-risk baseline gets **95% accuracy** and **0.974 F1** while missing every low-risk record (specificity **0**). Accuracy and positive-class F1 alone are not informative here.
- **Synthetic-label limitation:** Inputs are sampled from hand-set distributions; labels are thresholded from a hand-authored weighted signal plus Gaussian noise. There are no verified incident, delivery, schedule, or outcome labels, no organization/time effects, and no demonstrated real-world base rate. Strong scores primarily show recovery of the simulator's rule.

## Before real-world deployment

1. Define the outcome and prediction horizon with project-domain experts; obtain representative, consented, quality-controlled historical outcomes across organizations and time.
2. Check label quality, missingness, class prevalence, subgroup coverage, and feature availability at the actual prediction point; prevent post-outcome or outcome-proxy fields from entering predictors.
3. Use group/time-aware splits where records share projects, organizations, or time periods; retain a locked external test set and use nested CV for any model/hyperparameter selection.
4. Evaluate class-sensitive metrics (including specificity, balanced accuracy, PR-AUC and calibration), uncertainty intervals, threshold trade-offs, subgroup performance, and a simple baseline. Collect enough minority outcomes for stable estimates.
5. Conduct prospective/shadow validation, monitor drift and calibration, document limitations, and require human review appropriate to the decision impact.

**Conclusion:** This experiment supports only the statement that Logistic Regression best reproduced this particular synthetic labeling process among the tested settings. It does **not** establish real-world accuracy, readiness, safety, or suitability for production.
