import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from google.colab import drive
drive.mount('/content/drive')
path = "/content/drive/MyDrive/emi_shielding_large.csv.xlsx"
df = pd.read_excel(path)
print(df.head())
data = pd.read_excel("emi_shielding_large.csv.xlsx")

print("Dataset Shape:", data.shape)
print("\nFirst 5 rows:\n", data.head())
le = LabelEncoder()
data['Material'] = le.fit_transform(data['Material'])

# Features and target
X = data.drop("Shielding_Effectiveness_dB", axis=1)
y = data["Shielding_Effectiveness_dB"]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("Linear Regression Results:")
print(" MSE:", mean_squared_error(y_test, y_pred_lr))
print(" R2 Score:", r2_score(y_test, y_pred_lr))

print("\nRandom Forest Results:")
print(" MSE:", mean_squared_error(y_test, y_pred_rf))
print(" R2 Score:", r2_score(y_test, y_pred_rf))
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred_rf, color="blue", alpha=0.6, label="Predicted vs Actual")
plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")  # reference line
plt.xlabel("Actual SE (dB)")
plt.ylabel("Predicted SE (dB)")
plt.title("Random Forest: Actual vs Predicted")
plt.legend()
plt.show()

# Feature Importance
features = X.columns
importances = rf.feature_importances_

plt.figure(figsize=(8,4))
sns.barplot(x=importances, y=features, palette="viridis")
plt.title("Feature Importance (Random Forest)")plt.show()
plt.show()
new_sample = pd.DataFrame([[le.transform(["ITO"])[0], 1.0, 2000, 12]],
                          columns=["Material","Thickness_mm","Conductivity_Scm","Frequency_GHz"])

new_scaled = scaler.transform(new_sample)
predicted_se = rf.predict(new_scaled)

print("Predicted Shielding Effectiveness (dB):", round(predicted_se[0], 2))
