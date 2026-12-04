import pandas as pd
from pathlib import Path

url = "https://raw.githubusercontent.com/edanurb/Water-Quality-Dataset-pytorch/main/water_potability.csv"

df = pd.read_csv(url)

folder = Path("dataset")
folder.mkdir(exist_ok=True)

df.to_csv(folder / "water_potability.csv", index=False)

print("Dataset saved successfully!")
print("Shape:", df.shape)
print(df.head())
