import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/water_potability_cleaned.csv")

# Create new features
df["ph_hardness_ratio"] = df["ph"] / df["Hardness"]

df["conductivity_solids_ratio"] = (
    df["Conductivity"] / df["Solids"]
)

df["organic_chloramine_ratio"] = (
    df["Organic_carbon"] / df["Chloramines"]
)

df["ph_squared"] = df["ph"] ** 2

df["conductivity_turbidity_ratio"] = (
    df["Conductivity"] / df["Turbidity"]
)

print("Feature Engineering Completed!")
print("New Dataset Shape:", df.shape)

print("\nNew Features:")
print(df[[
    "ph_hardness_ratio",
    "conductivity_solids_ratio",
    "organic_chloramine_ratio",
    "ph_squared",
    "conductivity_turbidity_ratio"
]].head())

# Save dataset
df.to_csv("dataset/water_potability_features.csv", index=False)

print("\nFeature dataset saved successfully!")