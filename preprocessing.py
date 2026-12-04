
import pandas as pd
from sklearn.impute import SimpleImputer

# Load dataset
df = pd.read_csv("dataset/water_potability.csv")

print("Before Imputation:")
print(df.isnull().sum())

# Median imputation
imputer = SimpleImputer(strategy="median")

columns_to_impute = [
    "ph",
    "Sulfate",
    "Trihalomethanes"
]

df[columns_to_impute] = imputer.fit_transform(
    df[columns_to_impute]
)

print("\nAfter Imputation:")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("dataset/water_potability_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("Final Shape:", df.shape)

