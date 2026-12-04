import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class IQRHandler(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        X = pd.DataFrame(X)

        self.lower = X.quantile(0.25) - (
            1.5 * (X.quantile(0.75) - X.quantile(0.25))
        )

        self.upper = X.quantile(0.75) + (
            1.5 * (X.quantile(0.75) - X.quantile(0.25))
        )

        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()

        X = X.clip(
            lower=self.lower,
            upper=self.upper,
            axis=1
        )

        return X.to_numpy()

if __name__ == "__main__":

    import pandas as pd

    df = pd.read_csv("dataset/water_potability_features.csv")

    X = df.drop(columns=["Potability"])

    handler = IQRHandler()

    handler.fit(X)

    cleaned_data = handler.transform(X)

    print("IQR Outlier Handling Completed!")
    print("Original Shape:", X.shape)
    print("After Handling:", cleaned_data.shape)