
import pandas as pd

df = pd.read_csv("dataset/water_potability.csv")

print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Distribution:")
print(df["Potability"].value_counts())

print("\nDataset Information:")
print(df.info())
