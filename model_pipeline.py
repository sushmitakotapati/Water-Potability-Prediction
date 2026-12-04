
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. FEATURE ENGINEERING
# --------------------------------------------------

class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()

        eps = 1e-6

        X["ph_hardness_ratio"] = (
            X["ph"] / (X["Hardness"] + eps)
        )

        X["conductivity_solids_ratio"] = (
            X["Conductivity"] / (X["Solids"] + eps)
        )

        X["organic_chloramine_ratio"] = (
            X["Organic_carbon"] / (X["Chloramines"] + eps)
        )

        X["ph_squared"] = X["ph"] ** 2

        X["conductivity_turbidity_ratio"] = (
            X["Conductivity"] / (X["Turbidity"] + eps)
        )

        return X


# --------------------------------------------------
# 2. IQR OUTLIER HANDLING
# --------------------------------------------------

class IQRClipper(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)

        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1

        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)

        return np.clip(
            X,
            self.lower_,
            self.upper_
        )


# --------------------------------------------------
# 3. DATASET LOADING
# --------------------------------------------------

def load_dataset(base_dir):

    candidates = [
        base_dir / "dataset" / "water_potability.csv",
        base_dir / "water_potability.csv",
        base_dir / "dataset" / "water_potability_cleaned.csv",
    ]

    for file in candidates:
        if file.exists():
            print(f"Dataset loaded: {file}")
            return pd.read_csv(file)

    raise FileNotFoundError(
        "Water potability dataset not found."
    )


# --------------------------------------------------
# 4. MODEL PIPELINE
# --------------------------------------------------

def create_pipeline(classifier):

    return ImbPipeline(steps=[

        ("feature_engineering", FeatureEngineer()),

        ("imputer", SimpleImputer(strategy="median")),

        ("outlier_handler", IQRClipper()),

        ("scaler", StandardScaler()),

        ("smote", SMOTE(
            random_state=42,
            k_neighbors=3
        )),

        ("classifier", classifier)

    ])


# --------------------------------------------------
# 5. CHART GENERATION
# --------------------------------------------------

def save_charts(models_dir, results, best_name):

    models_dir.mkdir(parents=True, exist_ok=True)

    # ROC Curve
    plt.figure(figsize=(8, 6))

    for name, result in results.items():

        fpr, tpr, _ = roc_curve(
            result["y_test"],
            result["probabilities"]
        )

        plt.plot(
            fpr,
            tpr,
            label=f'{name} (AUC={result["auc"]:.4f})'
        )

    plt.plot([0, 1], [0, 1], "k--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        models_dir / "roc_curve.png",
        dpi=150
    )

    plt.close()

    # Confusion Matrix
    best_result = results[best_name]

    ConfusionMatrixDisplay.from_predictions(
        best_result["y_test"],
        best_result["predictions"]
    )

    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()

    plt.savefig(
        models_dir / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # Feature Importance
    classifier = best_result["pipeline"].named_steps[
        "classifier"
    ]

    if hasattr(classifier, "feature_importances_"):

        feature_names = (
            best_result["pipeline"]
            .named_steps["feature_engineering"]
            .transform(
                best_result["X_test"].iloc[:1]
            )
            .columns
        )

        importance = pd.Series(
            classifier.feature_importances_,
            index=feature_names
        ).sort_values(ascending=False).head(10).sort_values()

        plt.figure(figsize=(8, 6))

        importance.plot.barh()

        plt.title(f"Feature Importance - {best_name}")
        plt.xlabel("Importance")
        plt.tight_layout()

        plt.savefig(
            models_dir / "feature_importance.png",
            dpi=150
        )

        plt.close()


# --------------------------------------------------
# 6. MAIN FUNCTION
# --------------------------------------------------

def main():

    base_dir = Path(__file__).resolve().parent.parent

    models_dir = base_dir / "models"
    reports_dir = base_dir / "reports"

    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    df = load_dataset(base_dir)

    required_columns = [
        "ph",
        "Hardness",
        "Solids",
        "Chloramines",
        "Sulfate",
        "Conductivity",
        "Organic_carbon",
        "Trihalomethanes",
        "Turbidity",
        "Potability",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    df["Potability"] = pd.to_numeric(
        df["Potability"],
        errors="coerce"
    )

    df = df.dropna(subset=["Potability"])

    X = df.drop(columns=["Potability"])

    y = df["Potability"].astype(int)

    print("\nOriginal dataset shape:", df.shape)
    print("\nOriginal class distribution:")
    print(y.value_counts().sort_index())

    # Split BEFORE fitting preprocessing or SMOTE.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    print("\nTraining rows:", len(X_train))
    print("Untouched test rows:", len(X_test))

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTest class distribution:")
    print(y_test.value_counts().sort_index())

    # --------------------------------------------------
    # 7. CLASSIFIERS
    # --------------------------------------------------

    classifiers = {

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=3,
            min_samples_split=5,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42
        )
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = {}
    summary = []

    best_name = None
    best_pipeline = None
    best_f1 = -1

    # --------------------------------------------------
    # 8. TRAINING AND EVALUATION
    # --------------------------------------------------

    for name, classifier in classifiers.items():

        print("\n" + "=" * 55)
        print(f"MODEL: {name}")
        print("=" * 55)

        pipeline = create_pipeline(classifier)

        # Every CV fold gets its own imputation,
        # scaling and SMOTE fitted only on that fold.
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1
        )

        print("\n5-Fold Cross Validation:")

        for metric in scoring:

            scores = cv_results[
                f"test_{metric}"
            ]

            print(
                f"{metric.upper()}: "
                f"{scores.mean():.4f} "
                f"+/- {scores.std():.4f}"
            )

        # Fit only on the training partition.
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        probabilities = pipeline.predict_proba(
            X_test
        )[:, 1]

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        auc = roc_auc_score(
            y_test,
            probabilities
        )

        print("\nUntouched Test Set Results:")

        print(
            f"Accuracy: {accuracy:.4f}"
        )

        print(
            f"Precision: {precision:.4f}"
        )

        print(
            f"Recall: {recall:.4f}"
        )

        print(
            f"F1-score: {f1:.4f}"
        )

        print(
            f"ROC-AUC: {auc:.4f}"
        )

        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        results[name] = {
            "pipeline": pipeline,
            "predictions": predictions,
            "probabilities": probabilities,
            "y_test": y_test,
            "X_test": X_test,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc": auc
        }

        summary.append({
            "Model": name,
            "CV_F1_Mean": cv_results["test_f1"].mean(),
            "CV_F1_Std": cv_results["test_f1"].std(),
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "ROC_AUC": auc
        })

        model_filename = (
            name.lower().replace(" ", "_") + ".pkl"
        )

        joblib.dump(
            pipeline,
            models_dir / model_filename
        )

        if f1 > best_f1:

            best_f1 = f1
            best_name = name
            best_pipeline = pipeline

    # --------------------------------------------------
    # 9. SAVE RESULTS
    # --------------------------------------------------

    summary_df = pd.DataFrame(summary)

    print("\n\nFINAL MODEL COMPARISON")
    print(summary_df.to_string(index=False))

    summary_df.to_csv(
        reports_dir / "model_comparison.csv",
        index=False
    )

    save_charts(
        models_dir,
        results,
        best_name
    )

    # Save complete pipeline.
    # Raw input features are passed to this pipeline.
    joblib.dump(
        {
            "model": best_pipeline,
            "features": list(X.columns),
            "best_model": best_name
        },
        base_dir / "potability_model.joblib"
    )

    print("\n" + "=" * 55)
    print("BEST MODEL:", best_name)
    print(f"TEST ACCURACY: {results[best_name]['accuracy']:.4f}")
    print(f"TEST F1-SCORE: {results[best_name]['f1']:.4f}")
    print(f"TEST ROC-AUC: {results[best_name]['auc']:.4f}")
    print("=" * 55)

    print("\nModels saved in:", models_dir)
    print("Comparison saved in:", reports_dir)


if __name__ == "__main__":
    main()
