import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

df = pd.read_csv("dataset/water_potability_features.csv")

X = df.drop(columns=["Potability"])
y = df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Before SMOTE:")
print(y_train.value_counts())

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train, y_train
)

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

print("\nTraining Shape Before:", X_train.shape)
print("Training Shape After:", X_train_smote.shape)

print("Testing Shape:", X_test.shape)