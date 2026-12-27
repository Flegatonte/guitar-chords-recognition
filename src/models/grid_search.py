from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
if __package__:
    from .data import load_features, split_by_video
else:
    from data import load_features, split_by_video

# Restrict tuning to the same training partition used by evaluation.
X, y, groups = load_features()
train_idx, _ = split_by_video(X, y, groups)
X, y, groups = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]

# 2. Define complex grid
# We test deep vs shallow, and different split qualities
param_grid = {
    'n_estimators': [500, 1000],
    'max_depth': [10, 15, 20, None],
    'min_samples_leaf': [1, 2, 4],
    'min_samples_split': [2, 5],
    'max_features': ['sqrt', 'log2'],
    'criterion': ['gini', 'entropy'],
    'class_weight': ['balanced', 'balanced_subsample']
}

# 3. Setup CV
sgkf = StratifiedGroupKFold(n_splits=5)
rf = RandomForestClassifier(random_state=42)

# 4. Search
print("Starting grouped grid search on training videos...")
grid_search = GridSearchCV(rf, param_grid, cv=sgkf, scoring='f1_macro', n_jobs=-1, verbose=2)
grid_search.fit(X, y, groups=groups)

print("\nWINNING PARAMETERS:")
print(grid_search.best_params_)
print(f"Best CV Score: {grid_search.best_score_:.4f}")