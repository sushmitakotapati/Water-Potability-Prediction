import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load feature dataset
df = pd.read_csv("dataset/water_potability_features.csv")

# Separate input features and target
X = df.drop(columns=["Potability"])
y = df["Potability"]

# Create scaler
scaler = StandardScaler()

# Scale features (exploratory test only)
X_scaled = scaler.fit_transform(X)

print("Feature Scaling Completed!")
print("Original Shape:", X.shape)
print("Scaled Shape:", X_scaled.shape)

print("\nFirst 5 Scaled Rows:")
print(X_scaled[:5])