import pandas as pd

df = pd.read_csv("dataset/water_potability_features.csv")

# Select numerical input features
columns = df.drop(columns=["Potability"]).columns

print("Outlier Analysis using IQR\n")

for column in columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower) |
        (df[column] > upper)
    ]

    print(f"{column}: {len(outliers)} outliers")