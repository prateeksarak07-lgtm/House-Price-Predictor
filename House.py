from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. Load the generated dataset
# --------------------------------------------------

# Looks for houseprices.csv in the same folder as this script
DATA_PATH = Path(__file__).resolve().parent / "houseprices.csv"

df = pd.read_csv(DATA_PATH)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())


# --------------------------------------------------
# 2. Exploratory Data Analysis (EDA)
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.scatter(df["Area"], df["Price"], alpha=0.6)
plt.xlabel("Area (sq. ft.)")
plt.ylabel("Price (Lakhs)")
plt.title("Area vs House Price")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 3. Separate input features (X) and target (y)
# --------------------------------------------------

X = df[["Area", "Bedrooms", "Bathrooms"]]
y = df["Price"]


# --------------------------------------------------
# 4. Split data into training and testing sets
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 5. Train the Linear Regression model
# --------------------------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

print("\nIntercept:", model.intercept_)
print("Coefficients:", model.coef_)


# --------------------------------------------------
# 6. Make predictions on the test set
# --------------------------------------------------

y_pred = model.predict(X_test)

print("\nActual Prices:", list(y_test.round(2)))
print("Predicted Prices:", list(np.round(y_pred, 2)))


# --------------------------------------------------
# 7. Evaluate the model
# --------------------------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE:", round(mae, 2), "Lakhs")
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2), "Lakhs")
print("R2 Score:", round(r2, 4))


# --------------------------------------------------
# 8. Predict the price of a new house
# --------------------------------------------------

new_house = pd.DataFrame({
    "Area": [1600],
    "Bedrooms": [3],
    "Bathrooms": [2]
})

predicted_price = model.predict(new_house)

print(
    "\nPredicted House Price:",
    round(predicted_price[0], 2),
    "Lakhs"
)
