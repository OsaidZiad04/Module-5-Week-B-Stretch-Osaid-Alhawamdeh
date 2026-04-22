# Module 5 Week B Stretch: Analysis

## Part 1 Analysis: GridSearchCV Results

Based on the results of the Grid Search and the generated heatmap, we can observe the following:

1. **Impact of Hyperparameters:** The `max_depth` parameter has the most significant impact on the F1 score. As seen in the heatmap, changing the depth from 3 to 10 or 20 causes the F1 score to plummet drastically (from ~0.33 down to ~0.06). In contrast, the number of trees (`n_estimators`) has only a minimal effect on the performance across all depth levels.
2. **Sweet Spot vs. Plateau:** There is a clear "sweet spot" at shallower depths, specifically at `max_depth=3`, where the F1 score reaches its peak (0.3376 with 200 estimators). Performance does not plateau; it aggressively degrades as the trees grow deeper.
3. **Underfitting vs. Overfitting:** The model is at a severe risk of **overfitting** for this dataset. The fact that deep, unconstrained trees (`max_depth=20` or `None`) perform terribly on the validation folds indicates that they are memorizing the training data but failing to generalize to unseen data.
4. **Grid Expansion:** Based on these results, I would expand the grid in the direction of **stronger regularization** (simpler models). Since `max_depth=3` was the best boundary tested, we should test even shallower trees like `max_depth=1` or `2`. Additionally, experimenting with larger values for `min_samples_leaf` or `min_samples_split` could help prevent the model from learning noise in this highly imbalanced dataset.

---

## Part 2 Analysis: Nested Cross-Validation

Based on the nested cross-validation results, the Decision Tree exhibits a significantly larger absolute gap (selection bias) between its inner and outer CV scores (|-0.0235|) compared to the Random Forest, which has a nearly non-existent gap (0.0024). 

1. **Variance and Selection Bias:** This perfectly aligns with the theoretical differences between these models. Decision Trees inherently suffer from high variance, meaning their structure and optimal hyperparameters are highly sensitive to the specific training data split. Random Forests, on the other hand, reduce this variance through bagging (bootstrap aggregating), making their performance and hyperparameter selections much more stable and resistant to data fluctuations.
2. **Trustworthiness of Scores:** Because of this stability, the `GridSearchCV.best_score_` from Part 1 is highly trustworthy for the Random Forest. The tiny selection bias (0.0024) proves that its inner CV score (0.3518) is an honest and accurate reflection of its true generalization performance (0.3493). Conversely, the Decision Tree's score from a standard Grid Search is much less reliable; the larger gap indicates that its performance estimation is unstable and heavily tied to the specific data it was tuned on.
3. **Connection to Held-out Test Sets:** This concept ties directly back to the importance of a held-out test set discussed in Week A. In standard hyperparameter tuning, the data used to select the best parameters is the same data used to report the final score, leading to a form of optimistic bias (the model's parameters "learned" the validation folds). Nested CV fixes this by treating the entire tuning process as a black box inside an outer loop. The outer test folds act precisely like a strict held-out test set: they evaluate the completely tuned model on data that was never seen during either the training or the hyperparameter selection phase, guaranteeing an honest performance estimate.