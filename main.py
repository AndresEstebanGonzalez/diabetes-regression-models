import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score

# === Load dataset from CSV ===
DATA_PATH = "data/diabetes.csv"
df = pd.read_csv(DATA_PATH)

# Select features (X) and target (y)
features = ['age', 'sex', 'bmi', 'bp', 's1', 's2', 's3', 's4', 's5', 's6']
X, y = df[features], df['target']

# === Train/test split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=1, test_size=0.2)

# === Define models ===
linear_regression_model = LinearRegression()
ridge_regression_model = Ridge(alpha=0.01)  # Ridge with small regularization
random_forest_regressor_model = RandomForestRegressor()  # default RF
gradient_boosting_regressor_model = GradientBoostingRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=2
)  # tuned Gradient Boosting

# === Train models ===
linear_regression_model.fit(X_train, y_train)
ridge_regression_model.fit(X_train, y_train)
random_forest_regressor_model.fit(X_train, y_train)
gradient_boosting_regressor_model.fit(X_train, y_train)

# === Make predictions ===
y_pred_linear = linear_regression_model.predict(X_test)
y_pred_ridge = ridge_regression_model.predict(X_test)
y_pred_random = random_forest_regressor_model.predict(X_test)
y_pred_gradient = gradient_boosting_regressor_model.predict(X_test)

# === Collect baseline results into dictionary ===
results = {
    "Model": ["Ridge", "Random", "Linear", "Gradient"],
    "MAE": [
        mean_absolute_error(y_test, y_pred_ridge),
        mean_absolute_error(y_test, y_pred_random),
        mean_absolute_error(y_test, y_pred_linear),
        mean_absolute_error(y_test, y_pred_gradient),
    ],
    "MedAE": [
        median_absolute_error(y_test, y_pred_ridge),
        median_absolute_error(y_test, y_pred_random),
        median_absolute_error(y_test, y_pred_linear),
        median_absolute_error(y_test, y_pred_gradient),
    ],
    "R²": [
        r2_score(y_test, y_pred_ridge),
        r2_score(y_test, y_pred_random),
        r2_score(y_test, y_pred_linear),
        r2_score(y_test, y_pred_gradient),
    ],
}

# Convert results to DataFrame and sort by MAE
df_results = pd.DataFrame(results)
print(df_results.round(3).sort_values("MAE"))

# === Hyperparameter tuning loop for Gradient Boosting ===
# Define ranges to explore
n_estimators_list = [100, 300, 500]
learning_rate_list = [0.05, 0.1, 0.2]
max_depth_list = [2, 3]

# Collect results for each parameter combination
gb_results = []

for n in n_estimators_list:
    for lr in learning_rate_list:
        for md in max_depth_list:
            model = GradientBoostingRegressor(
                n_estimators=n,
                learning_rate=lr,
                max_depth=md,
                random_state=42
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            gb_results.append({
                "n_estimators": n,
                "learning_rate": lr,
                "max_depth": md,
                "MAE": mean_absolute_error(y_test, y_pred),
                "MedAE": median_absolute_error(y_test, y_pred),
                "R²": r2_score(y_test, y_pred)
            })

# Show hyperparameter search results
df_gb_results = pd.DataFrame(gb_results)
print(df_gb_results.round(3).sort_values("MAE"))

"""
# === Additional experiment with Ridge & Lasso ===
# (Commented out for now; can be used to explore effect of alpha)
from sklearn.linear_model import Ridge, Lasso

alphas = [0.01, 0.1, 1, 10, 100]
lin_results = []

for a in alphas:
    ridge = Ridge(alpha=a, random_state=42)
    lasso = Lasso(alpha=a, max_iter=10000, random_state=42)

    for name, model in [("Ridge", ridge), ("Lasso", lasso)]:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        lin_results.append({
            "Model": f"{name} (alpha={a})",
            "MAE": mean_absolute_error(y_test, y_pred),
            "MedAE": median_absolute_error(y_test, y_pred),
            "R²": r2_score(y_test, y_pred)
        })

df_lin_results = pd.DataFrame(lin_results)
print(df_lin_results.round(3).sort_values("MAE"))
"""
