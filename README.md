# Module 5 Week B Stretch: Hyperparameter Tuning & Nested Cross-Validation

This repository contains the solution for the Honors Track stretch assignment for Module 5 Week B. The project explores advanced model evaluation techniques, focusing on the differences between standard hyperparameter tuning and honest performance estimation using nested cross-validation.

## Project Structure

* **`stretch_5b.py`**: The main Python script containing the implementation for both parts:
  * **Part 1:** Systematically tuning a `RandomForestClassifier` using `GridSearchCV`.
  * **Part 2:** Implementing Nested Cross-Validation to evaluate the selection bias of the inner CV loop across Random Forest and Decision Tree models.
* **`heatmap.png`**: A visualization showing the impact of `max_depth` and `n_estimators` on the F1 score for the Random Forest model.
* **`analysis.md`**: Contains the analytical answers regarding model complexity, overfitting risks, and the comparison of selection bias between model families.
* **`data/`**: Directory containing the `telecom_churn.csv` dataset used for training and evaluating the models.

## Key Learnings & Takeaways

* **Hyperparameter Impact:** Identified that tree depth (`max_depth`) has a far greater impact on model performance than the number of trees (`n_estimators`) for this specific dataset.
* **Overfitting Risks:** Demonstrated how deep trees severely overfit imbalanced datasets, highlighting the need for strong regularization (shallow trees).
* **Selection Bias:** Proved that standard `GridSearchCV` scores are optimistically biased because hyperparameters are tuned and evaluated on the same data.
* **Nested CV:** Successfully implemented nested cross-validation to get an honest estimate of generalization performance, showing that Random Forests (due to bagging) have significantly less selection bias compared to single Decision Trees.