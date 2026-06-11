# Multi‑output regression for Poisson’s ratio and modulus of elasticity
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, IsolationForest
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_squared_error

# =============================================================================
# PLOT SETTINGS FOR SCIENTIFIC PUBLICATIONS
# =============================================================================
plt.rcParams['font.size'] = 8
plt.rcParams['axes.labelsize'] = 8
plt.rcParams['axes.titlesize'] = 9
plt.rcParams['legend.fontsize'] = 7
plt.rcParams['xtick.labelsize'] = 7
plt.rcParams['ytick.labelsize'] = 7

# Figure sizes (width, height) in inches – suitable for single column in journals
RESIDUAL_FIGSIZE = (4, 3)       # residual plots
COMPARISON_FIGSIZE = (5, 4)     # model comparison plots

# =============================================================================
# OPTIONAL: VIF (requires statsmodels)
# =============================================================================
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    import statsmodels.api as sm
    statsmodels_available = True
except ImportError:
    statsmodels_available = False
    print("Note: statsmodels not installed. VIF calculation will be skipped. Install with: pip install statsmodels")

# =============================================================================
# 1. LOAD DATA
# =============================================================================
train_data = pd.read_csv('train_data_11_seed123.csv', sep=';', header=None)
test_data  = pd.read_csv('test_data_11_seed123.csv', sep=';', header=None)

X_train = train_data.iloc[:, :11].values   # 11 inputs
y_train = train_data.iloc[:, 11:13].values # 2 outputs: col11 = Poisson's Ratio, col12 = Modulus of Elasticity

X_test = test_data.iloc[:, :11].values
y_test = test_data.iloc[:, 11:13].values

print("Train shapes:", X_train.shape, y_train.shape)
print("Test shapes :", X_test.shape, y_test.shape)
print("\n" + "="*60)

# =============================================================================
# 2. MULTICOLLINEARITY CHECK (VIF)
# =============================================================================
if statsmodels_available:
    print("\n--- Variance Inflation Factor (VIF) for each feature ---")
    X_with_const = sm.add_constant(X_train)
    vif_data = pd.DataFrame()
    vif_data["Feature"] = [f"X{i}" for i in range(11)]
    vif_data["VIF"] = [variance_inflation_factor(X_with_const, i+1) for i in range(11)]
    print(vif_data)
    if any(vif_data["VIF"] > 10):
        print("Warning: Some features have VIF > 10, indicating high multicollinearity.")
    else:
        print("No severe multicollinearity detected (all VIF <= 10).")
    print("\n" + "="*60)

# =============================================================================
# 3. OUTLIER DETECTION (Isolation Forest)
# =============================================================================
print("\n--- Outlier detection on training data ---")
iso_forest = IsolationForest(contamination=0.1, random_state=42)
outlier_labels = iso_forest.fit_predict(X_train)
n_outliers = np.sum(outlier_labels == -1)
print(f"Number of potential outliers detected: {n_outliers} out of {len(X_train)}")
outlier_indices = np.where(outlier_labels == -1)[0]
print("Indices of outliers:", outlier_indices)
print("\n" + "="*60)

# =============================================================================
# 4. HYPERPARAMETER TUNING FOR RANDOM FOREST
# =============================================================================
param_grid = {
    'estimator__n_estimators': [50, 100, 200],
    'estimator__max_depth': [None, 10, 20],
    'estimator__min_samples_split': [2, 5, 10]
}
rf = RandomForestRegressor(random_state=42)
multi_rf = MultiOutputRegressor(rf)
grid = GridSearchCV(multi_rf, param_grid, cv=5, scoring='r2')
grid.fit(X_train, y_train)

print("Best parameters:", grid.best_params_)
print("Best cross-val R² (averaged):", grid.best_score_)
print("\n" + "="*60)

# =============================================================================
# 5. BEST RANDOM FOREST MODEL – PREDICTIONS & EVALUATION
# =============================================================================
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

# Store results for summary table (using generic keys for code simplicity)
results = []

rf_metrics = {
    'Model': 'Random Forest (tuned)',
    'Poisson_R2': r2_score(y_test[:, 0], y_pred[:, 0]),
    'Poisson_RMSE': np.sqrt(mean_squared_error(y_test[:, 0], y_pred[:, 0])),
    'Modulus_R2': r2_score(y_test[:, 1], y_pred[:, 1]),
    'Modulus_RMSE': np.sqrt(mean_squared_error(y_test[:, 1], y_pred[:, 1]))
}
results.append(rf_metrics)

print("\n--- Random Forest Test Performance ---")
print(f"Poisson's Ratio: R² = {rf_metrics['Poisson_R2']:.3f}, RMSE = {rf_metrics['Poisson_RMSE']:.3f}")
print(f"Modulus of Elasticity: R² = {rf_metrics['Modulus_R2']:.3f}, RMSE = {rf_metrics['Modulus_RMSE']:.3f}")
print("\n" + "="*60)

# =============================================================================
# 6. MANUAL CROSS‑VALIDATION WITH BEST HYPERPARAMETERS (per‑output R²)
# =============================================================================
best_params = best_model.get_params()
rf_params = {k.replace('estimator__', ''): v for k, v in best_params.items() if k.startswith('estimator__')}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
r2_poisson, r2_modulus = [], []
for train_idx, val_idx in kf.split(X_train):
    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]
    
    cv_model = MultiOutputRegressor(RandomForestRegressor(**rf_params))
    cv_model.fit(X_tr, y_tr)
    y_pred_val = cv_model.predict(X_val)
    
    r2_poisson.append(r2_score(y_val[:, 0], y_pred_val[:, 0]))
    r2_modulus.append(r2_score(y_val[:, 1], y_pred_val[:, 1]))

print("\n--- Cross‑validation R² (5-fold) ---")
print(f"Poisson's Ratio: {np.mean(r2_poisson):.3f} ± {np.std(r2_poisson):.3f}")
print(f"Modulus of Elasticity: {np.mean(r2_modulus):.3f} ± {np.std(r2_modulus):.3f}")
print("\n" + "="*60)

# =============================================================================
# 7. FEATURE IMPORTANCES
# =============================================================================
importances_poisson = best_model.estimators_[0].feature_importances_
importances_modulus = best_model.estimators_[1].feature_importances_
print("\n--- Feature Importances ---")
print("Poisson's Ratio:", importances_poisson)
print("Modulus of Elasticity:", importances_modulus)
print("\n" + "="*60)

# =============================================================================
# Feature Importance Visualization (automated from best_model)
# =============================================================================

# Define feature names in the same order as your 11 inputs
feature_names = ['Force', 'Angle', 'Mat_1000', 'Mat_0100', 'Mat_0010', 
                 'Area (A)', 'Solid Area (a)', 'Volume (V)', 
                 'Diag Diam (D_c)', 'Vert Diam (D_d)', 'Mat_0001']

# Use the already computed importances
poisson_imp = importances_poisson  # from best_model.estimators_[0]
modulus_imp = importances_modulus  # from best_model.estimators_[1]

# Create a two-panel horizontal bar chart
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), dpi=600)
fig.suptitle('Random Forest Feature Importances', fontsize=12)

# Sort features by importance for cleaner visualization
sort_idx_poisson = np.argsort(poisson_imp)
sort_idx_modulus = np.argsort(modulus_imp)

# Poisson's Ratio subplot
ax1.barh(range(len(feature_names)), poisson_imp[sort_idx_poisson], 
         color='steelblue', edgecolor='black')
ax1.set_yticks(range(len(feature_names)))
ax1.set_yticklabels([feature_names[i] for i in sort_idx_poisson])
ax1.set_xlabel('Importance')
ax1.set_title("Poisson's Ratio")
ax1.grid(axis='x', alpha=0.3)

# Modulus of Elasticity subplot
ax2.barh(range(len(feature_names)), modulus_imp[sort_idx_modulus], 
         color='coral', edgecolor='black')
ax2.set_yticks(range(len(feature_names)))
ax2.set_yticklabels([feature_names[i] for i in sort_idx_modulus])
ax2.set_xlabel('Importance')
ax2.set_title('Modulus of Elasticity')
ax2.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('feature_importances.png', dpi=600, bbox_inches='tight')
plt.show()

# =============================================================================
# 8. RESIDUAL PLOTS (600 DPI) – SAVED AS PNG
# =============================================================================
for i, name in enumerate(['Poisson Ratio', 'Modulus of Elasticity']):
    residuals = y_test[:, i] - y_pred[:, i]
    plt.figure(dpi=600, figsize=RESIDUAL_FIGSIZE)
    plt.scatter(y_pred[:, i], residuals, alpha=0.6, s=10)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel(f'Predicted {name}')
    plt.ylabel('Residuals')
    plt.title(f'Residuals vs Predicted ({name})')
    plt.tight_layout()
    plt.savefig(f'residuals_{name.lower()}.png', dpi=600)
    plt.show()

# =============================================================================
# 9. LINEAR REGRESSION BASELINE (AND SAVE MODEL)
# =============================================================================
model_lin = MultiOutputRegressor(LinearRegression())        
model_lin.fit(X_train, y_train)
y_pred_lin = model_lin.predict(X_test)

print("\n--- Linear Regression Coefficients ---")
for i, estimator in enumerate(model_lin.estimators_):
    print(f"Output {i+1} (Poisson's Ratio)" if i == 0 else f"Output {i+1} (Modulus of Elasticity)")
    print(f"  Intercept (β0): {estimator.intercept_:.4f}")
    # Print coefficients for each of the 11 features
    for j, coef in enumerate(estimator.coef_):
        print(f"  β{j+1} for X{j+1}: {coef:.4f}")

# Save linear regression model
joblib.dump(model_lin, 'linear_regression_model.pkl')
print("Linear regression model saved as 'linear_regression_model.pkl'")

lin_metrics = {
    'Model': 'Linear Regression',
    'Poisson_R2': r2_score(y_test[:, 0], y_pred_lin[:, 0]),
    'Poisson_RMSE': np.sqrt(mean_squared_error(y_test[:, 0], y_pred_lin[:, 0])),
    'Modulus_R2': r2_score(y_test[:, 1], y_pred_lin[:, 1]),
    'Modulus_RMSE': np.sqrt(mean_squared_error(y_test[:, 1], y_pred_lin[:, 1]))
}
results.append(lin_metrics)

print("\n--- Linear Regression Test Performance ---")
print(f"Poisson's Ratio: R² = {lin_metrics['Poisson_R2']:.3f}, RMSE = {lin_metrics['Poisson_RMSE']:.3f}")
print(f"Modulus of Elasticity: R² = {lin_metrics['Modulus_R2']:.3f}, RMSE = {lin_metrics['Modulus_RMSE']:.3f}")
print("\n" + "="*60)

# =============================================================================
# 10. GRADIENT BOOSTING (AND SAVE MODEL)
# =============================================================================
print("\n--- Gradient Boosting Regressor ---")
gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
multi_gb = MultiOutputRegressor(gb)
multi_gb.fit(X_train, y_train)
y_pred_gb = multi_gb.predict(X_test)

# Save gradient boosting model
joblib.dump(multi_gb, 'gradient_boosting_model.pkl')
print("Gradient Boosting model saved as 'gradient_boosting_model.pkl'")

gb_metrics = {
    'Model': 'Gradient Boosting',
    'Poisson_R2': r2_score(y_test[:, 0], y_pred_gb[:, 0]),
    'Poisson_RMSE': np.sqrt(mean_squared_error(y_test[:, 0], y_pred_gb[:, 0])),
    'Modulus_R2': r2_score(y_test[:, 1], y_pred_gb[:, 1]),
    'Modulus_RMSE': np.sqrt(mean_squared_error(y_test[:, 1], y_pred_gb[:, 1]))
}
results.append(gb_metrics)

print(f"Poisson's Ratio: R² = {gb_metrics['Poisson_R2']:.3f}, RMSE = {gb_metrics['Poisson_RMSE']:.3f}")
print(f"Modulus of Elasticity: R² = {gb_metrics['Modulus_R2']:.3f}, RMSE = {gb_metrics['Modulus_RMSE']:.3f}")
print("\n" + "="*60)

# =============================================================================
# 11. MODEL COMPARISON PLOTS (600 DPI) – SAVED AS PNG
# =============================================================================
print("\n--- Generating comparison plots ---")
models = {
    'Random Forest (tuned)': y_pred,
    'Linear Regression': y_pred_lin,
    'Gradient Boosting': y_pred_gb
}
target_names = ['Poisson Ratio', 'Modulus of Elasticity']

for idx, name in enumerate(target_names):
    plt.figure(dpi=600, figsize=COMPARISON_FIGSIZE)
    for model_name, preds in models.items():
        plt.scatter(y_test[:, idx], preds[:, idx], alpha=0.6, s=10, label=model_name)
    plt.plot([y_test[:, idx].min(), y_test[:, idx].max()],
             [y_test[:, idx].min(), y_test[:, idx].max()],
             'k--', linewidth=1, label='Perfect prediction')
    plt.xlabel(f'Actual {name}')
    plt.ylabel(f'Predicted {name}')
    plt.title(f'{name}: Model Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'comparison_{name.lower()}.png', dpi=600)
    plt.show()

# =============================================================================
# 12. SUMMARY TABLE
# =============================================================================
summary_df = pd.DataFrame(results)
# Rename columns for display
summary_df.rename(columns={
    'Poisson_R2': "Poisson's Ratio R²",
    'Poisson_RMSE': "Poisson's Ratio RMSE",
    'Modulus_R2': "Modulus of Elasticity R²",
    'Modulus_RMSE': "Modulus of Elasticity RMSE"
}, inplace=True)

print("\n" + "="*60)
print("MODEL COMPARISON SUMMARY")
print("="*60)
print(summary_df.to_string(index=False))
print("="*60)

summary_df.to_csv('model_comparison.csv', index=False)
print("Summary table saved as 'model_comparison.csv'")

# =============================================================================
# 13. SAVE BEST RANDOM FOREST MODEL (already done, but repeat for clarity)
# =============================================================================
joblib.dump(best_model, 'best_random_forest_model.pkl')
print("Best Random Forest model saved as 'best_random_forest_model.pkl'")
print("\n" + "="*60)

# =============================================================================
# 14. EXAMPLE PREDICTIONS WITH ALL THREE SAVED MODELS
# =============================================================================
# Load models
rf_model = joblib.load('best_random_forest_model.pkl')
lr_model = joblib.load('linear_regression_model.pkl')
gb_model = joblib.load('gradient_boosting_model.pkl')
print("All models loaded successfully.")

# Single sample (must have 11 features in correct order)
single_sample = np.array([[0.85, 0.85, 0.15, 1.5, 40, 6.5, 10.2, 0, 1, 0, 0]])

# Print the title and the sample array
print("\nThe Predictions for sample data set:")
print(f"single_sample = np.array({single_sample.tolist()})")

# Predict with Random Forest
pred_rf = rf_model.predict(single_sample)
print(f"\nRandom Forest prediction:")
print(f"   Poisson's Ratio = {pred_rf[0,0]:.3f}")
print(f"   Modulus of Elasticity = {pred_rf[0,1]:.3f}")

# Predict with Linear Regression
pred_lr = lr_model.predict(single_sample)
print(f"Linear Regression prediction:")
print(f"   Poisson's Ratio = {pred_lr[0,0]:.3f}")
print(f"   Modulus of Elasticity = {pred_lr[0,1]:.3f}")

# Predict with Gradient Boosting
pred_gb = gb_model.predict(single_sample)
print(f"Gradient Boosting prediction:")
print(f"   Poisson's Ratio = {pred_gb[0,0]:.3f}")
print(f"   Modulus of Elasticity = {pred_gb[0,1]:.3f}")
