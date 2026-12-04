
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from feature_transformer import FeatureTransformer
from outlier_handler import IQRHandler


# 1. Load Dataset

df = pd.read_csv("dataset/water_potability.csv")

X = df.drop(columns=["Potability"])
y = df["Potability"]

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# 2. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# 3. Create Pipeline

pipeline = Pipeline([
    ("feature_engineering", FeatureTransformer()),
    ("imputation", SimpleImputer(strategy="median")),
    ("outlier_handling", IQRHandler()),
    ("scaling", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("model", RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ))
])


# 4. Define Hyperparameter Search Space

param_grid = {
    "model__n_estimators": [100, 150, 200],
    "model__max_depth": [None, 10, 15, 20],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2"],
    "model__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ]
}


# 5. Cross Validation

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 6. Randomized Search

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=12,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=2,
    refit=True
)

print("\nStarting Randomized Search...")
print("This may take some time. Please wait.")

search.fit(X_train, y_train)


# 7. Display Best Parameters

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(round(search.best_score_, 4))


# 8. Evaluate Best Model on Test Data

best_model = search.best_estimator_

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("\nFinal Test Results")

print("\nAccuracy:")
print(round(accuracy_score(y_test, y_pred), 4))

print("\nF1 Score:")
print(round(f1_score(y_test, y_pred), 4))

print("\nROC-AUC:")
print(round(roc_auc_score(y_test, y_prob), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# 9. Save Tuned Model

Path("models").mkdir(exist_ok=True)

joblib.dump(
    best_model,
    "models/random_forest_tuned.pkl"
)

print("\nTuned Model Saved Successfully!")
print("File: models/random_forest_tuned.pkl")
