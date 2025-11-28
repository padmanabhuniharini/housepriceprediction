import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib


from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load dataset
housing = fetch_california_housing(as_frame=True)
data = housing.frame  # pandas DataFrame

print("First 5 rows:")
print(data.head())

print("\nColumns:")
print(data.columns)

# 2. Basic info about the data
print("\nData info:")
print(data.info())

print("\nSummary statistics:")
print(data.describe())

# 3. Check for missing values
print("\nMissing values per column:")
print(data.isnull().sum())

# 4. Simple histogram of target variable (house price)
import matplotlib.pyplot as plt

plt.hist(data["MedHouseVal"], bins=30)
plt.xlabel("Median House Value (hundreds of thousands)")
plt.ylabel("Frequency")
plt.title("Distribution of House Prices")
plt.show()

# 5. Separate features (X) and target (y)
X = data.drop("MedHouseVal", axis=1)  # all columns except target
y = data["MedHouseVal"]              # target column

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# 6. Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTrain shapes:", X_train.shape, y_train.shape)
print("Test shapes:", X_test.shape, y_test.shape)

# 7. Create and train the model
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

print("\nModel trained!")

# 8. Make predictions on the test set
y_pred = lin_reg.predict(X_test)

# 9. Evaluate with MSE and R²
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"\nRMSE: {rmse:.3f}")
print(f"R² score: {r2:.3f}")

# 10. Plot actual vs predicted
plt.scatter(y_test, y_pred, alpha=0.3)
plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")
plt.show()

# 11. Predict for a custom input (one example from test set)
sample = X_test.iloc[0]   # pick first row from X_test
print("\nSample features (from X_test):")
print(sample)

sample_reshaped = sample.values.reshape(1, -1)
sample_pred = lin_reg.predict(sample_reshaped)

print(f"\nPredicted price for this house: {sample_pred[0]:.3f} (hundreds of thousands)")
print(f"Actual price for this house: {y_test.iloc[0]:.3f} (hundreds of thousands)")
# 12. Save the trained model to a file
joblib.dump(lin_reg, "house_price_model.pkl")
print("\nModel saved as house_price_model.pkl")


