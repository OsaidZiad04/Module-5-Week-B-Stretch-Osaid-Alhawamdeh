import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

# ==========================================
# PART 1: GridSearchCV & Heatmap
# ==========================================

print("--- Part 1: GridSearchCV ---")

# 1. Load Data
try:
    df = pd.read_csv("data/telecom_churn.csv")
except FileNotFoundError:
    print("Error: data/telecom_churn.csv not found. Please copy the data folder to this directory.")
    exit()

features = ["tenure", "monthly_charges", "total_charges",
            "num_support_calls", "senior_citizen", "has_partner",
            "has_dependents", "contract_months"]
X = df[features]
y = df["churned"]

# Split data (GridSearchCV will do CV on the training set)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Define Parameter Grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 10, 20, None],
    'min_samples_split': [2, 5, 10]
}

# 3. Setup RandomForest and GridSearchCV
rf = RandomForestClassifier(class_weight='balanced', random_state=42)
cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=cv_inner,
    scoring='f1',
    n_jobs=-1
)

# 4. Run Search
print("Running Grid Search (This might take a minute)...")
grid_search.fit(X_train, y_train)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best Inner CV F1 Score: {grid_search.best_score_:.4f}")

# 5. Extract results for Heatmap
results = pd.DataFrame(grid_search.cv_results_)

# Fix min_samples_split at the best value found
best_min_samples = grid_search.best_params_['min_samples_split']
heatmap_data = results[results['param_min_samples_split'] == best_min_samples].copy()

# Prepare data for heatmap
heatmap_data['param_max_depth'] = heatmap_data['param_max_depth'].fillna('None').astype(str)
pivot_table = heatmap_data.pivot(index='param_max_depth', columns='param_n_estimators', values='mean_test_score')

# Reorder index to keep logical progression (3, 5, 10, 20, None)
pivot_table = pivot_table.reindex(['3', '5', '10', '20', 'None'])

# 6. Plot Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(pivot_table, annot=True, cmap='viridis', fmt=".3f")
plt.title(f'F1 Score Heatmap (min_samples_split={best_min_samples})')
plt.xlabel('Number of Estimators (n_estimators)')
plt.ylabel('Max Depth (max_depth)')
plt.tight_layout()

# Save the plot automatically
plt.savefig('heatmap.png')
print("\nHeatmap saved as 'heatmap.png' in your directory.")
plt.show()

# ==========================================
# PART 2: Nested Cross-Validation
# ==========================================

print("\n--- Part 2: Nested Cross-Validation ---")
print("This will run ~1,500 model fits. Please wait...\n")

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

# 1. Setup outer CV loop (using a different random_state than inner loop)
cv_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=100)

# 2. Define parameter grid for Decision Tree
param_grid_dt = {
    'max_depth': [3, 5, 10, 20, None],
    'min_samples_split': [2, 5, 10]
}

# 3. Helper function to run Nested CV
def run_nested_cv(estimator, grid, model_name):
    inner_scores = []
    outer_scores = []
    
    print(f"Running Nested CV for {model_name}...")
    
    for train_ix, test_ix in cv_outer.split(X, y):
        # Split data for outer loop
        X_train_outer, X_test_outer = X.iloc[train_ix], X.iloc[test_ix]
        y_train_outer, y_test_outer = y.iloc[train_ix], y.iloc[test_ix]
        
        # Inner loop: GridSearchCV
        cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        search = GridSearchCV(estimator, grid, scoring='f1', cv=cv_inner, n_jobs=-1)
        search.fit(X_train_outer, y_train_outer)
        
        # Store the optimistic inner score
        inner_scores.append(search.best_score_)
        
        # Evaluate best model on outer test fold
        best_model = search.best_estimator_
        y_pred = best_model.predict(X_test_outer)
        
        # Calculate and store outer F1 score
        outer_f1 = f1_score(y_test_outer, y_pred, zero_division=0)
        outer_scores.append(outer_f1)
        
    return np.mean(inner_scores), np.mean(outer_scores)

# 4. Run Nested CV for both models
# Random Forest (reusing param_grid from Part 1)
rf_base = RandomForestClassifier(class_weight='balanced', random_state=42)
rf_inner_mean, rf_outer_mean = run_nested_cv(rf_base, param_grid, "Random Forest")

# Decision Tree
dt_base = DecisionTreeClassifier(class_weight='balanced', random_state=42)
dt_inner_mean, dt_outer_mean = run_nested_cv(dt_base, param_grid_dt, "Decision Tree")

# 5. Print Comparison Table
print("\nNested CV Comparison Table:")
print("-" * 75)
print(f"{'Metric':<40} | {'Random Forest':<15} | {'Decision Tree':<15}")
print("-" * 75)
print(f"{'Inner best_score_ (mean)':<40} | {rf_inner_mean:.4f}          | {dt_inner_mean:.4f}")
print(f"{'Outer nested CV score (mean)':<40} | {rf_outer_mean:.4f}          | {dt_outer_mean:.4f}")
print(f"{'Gap (inner - outer) [Selection Bias]':<40} | {rf_inner_mean - rf_outer_mean:.4f}          | {dt_inner_mean - dt_outer_mean:.4f}")
print("-" * 75)