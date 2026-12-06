# STEP 4: FEATURE ENGINEERING AND MODEL TRAINING

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load monthly demand data
df = pd.read_csv("monthly_demand.csv")

# Convert month into datetime
df["Month"] = pd.to_datetime(df["Month"])

# Feature Engineering
df["Month_Number"] = df["Month"].dt.month
df["Year"] = df["Month"].dt.year

# Create time index
df["Time_Index"] = range(len(df))

# Create lag features
df["Lag_1"] = df["Total_Demand"].shift(1)
df["Lag_2"] = df["Total_Demand"].shift(2)
df["Lag_3"] = df["Total_Demand"].shift(3)

# Rolling average
df["Rolling_Mean"] = (
    df["Total_Demand"].shift(1).rolling(3).mean()
)

# Remove missing values
df = df.dropna().reset_index(drop=True)

# Select Features
features = [
    "Month_Number",
    "Year",
    "Time_Index",
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Rolling_Mean"
]

X = df[features]
y = df["Total_Demand"]

# Chronological Train-Test Split
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Model 1: Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

# Model 2: Decision Tree
dt_model = DecisionTreeRegressor(
    max_depth=3,
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)

# Evaluation Function
def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print("\n", name)
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    return mae, rmse, r2


# Evaluate Linear Regression
lr_results = evaluate_model(
    "Linear Regression",
    y_test,
    lr_predictions
)

# Evaluate Decision Tree
dt_results = evaluate_model(
    "Decision Tree",
    y_test,
    dt_predictions
)

# Save Results
results = pd.DataFrame({
    "Month": df["Month"].iloc[split:],
    "Actual_Demand": y_test.values,
    "Linear_Regression": lr_predictions,
    "Decision_Tree": dt_predictions
})

results.to_csv(
    "demand_predictions.csv",
    index=False
)

# Visualize Predictions
plt.figure(figsize=(12, 6))

plt.plot(
    results["Month"],
    results["Actual_Demand"],
    marker="o",
    label="Actual Demand"
)

plt.plot(
    results["Month"],
    results["Linear_Regression"],
    marker="s",
    label="Linear Regression"
)

plt.plot(
    results["Month"],
    results["Decision_Tree"],
    marker="^",
    label="Decision Tree"
)

plt.title("Actual vs Predicted Logistics Demand")
plt.xlabel("Month")
plt.ylabel("Demand Quantity")

plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig("prediction_comparison.png")
plt.show()

print("\nModel training completed successfully!")
print("Prediction results saved!")