import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()

        X["ph_hardness_ratio"] = (
            X["ph"] / X["Hardness"].replace(0, float("nan"))
        )

        X["conductivity_solids_ratio"] = (
            X["Conductivity"] / X["Solids"].replace(0, float("nan"))
        )

        X["organic_chloramine_ratio"] = (
            X["Organic_carbon"] /
            X["Chloramines"].replace(0, float("nan"))
        )

        X["ph_squared"] = X["ph"] ** 2

        X["conductivity_turbidity_ratio"] = (
            X["Conductivity"] /
            X["Turbidity"].replace(0, float("nan"))
        )

        return X

if __name__ == "__main__":

    df = pd.read_csv("dataset/water_potability.csv")

    X = df.drop(columns=["Potability"])

    transformer = FeatureTransformer()

    X_transformed = transformer.fit_transform(X)

    print("Feature Transformer Test Successful!")
    print("Original Shape:", X.shape)
    print("Transformed Shape:", X_transformed.shape)
    print("\nNew Columns:")
    print(X_transformed.columns.tolist())