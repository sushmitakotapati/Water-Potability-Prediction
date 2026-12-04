import pandas as pd

df = pd.read_csv("dataset/water_potability_cleaned.csv")

print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFirst 5 Rows:")
print(df.head())