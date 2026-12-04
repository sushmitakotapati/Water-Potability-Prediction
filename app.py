
import sys
from pathlib import Path
from io import BytesIO

import pandas as pd
import joblib

from flask import Flask, render_template, request, send_file

# Import custom transformers used by the saved model
sys.path.insert(0, str(Path(__file__).parent / "src"))

from feature_transformer import FeatureTransformer
from outlier_handler import IQRHandler


app = Flask(__name__)

# Load trained model
model = joblib.load("models/random_forest_tuned.pkl")

FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        values = {}

        for feature in FEATURES:
            values[feature] = float(request.form[feature])

        input_data = pd.DataFrame([values], columns=FEATURES)

        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]

        confidence = round(float(max(probabilities)) * 100, 2)

        if prediction == 1:
            result = "Potable"
        else:
            result = "Not Potable"

        return render_template(
            "index.html",
            prediction=result,
            confidence=confidence
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            error="Please enter valid numeric values for all features."
        )


@app.route("/batch_predict", methods=["POST"])
def batch_predict():

    try:
        if "file" not in request.files:
            return "No file uploaded."

        file = request.files["file"]

        if file.filename == "":
            return "Please select a CSV file."

        if not file.filename.lower().endswith(".csv"):
            return "Please upload a CSV file."

        data = pd.read_csv(file)

        missing_columns = [
            col for col in FEATURES if col not in data.columns
        ]

        if missing_columns:
            return (
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

        input_data = data[FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )

        if input_data.isnull().any().any():
            return "CSV contains missing or invalid feature values."

        predictions = model.predict(input_data)
        probabilities = model.predict_proba(input_data)

        data["Prediction"] = [
            "Potable" if value == 1 else "Not Potable"
            for value in predictions
        ]

        data["Model_Confidence_Percent"] = (
            probabilities.max(axis=1) * 100
        ).round(2)

        output = BytesIO()
        data.to_csv(output, index=False)
        output.seek(0)

        return send_file(
            output,
            mimetype="text/csv",
            as_attachment=True,
            download_name="water_potability_predictions.csv"
        )

    except Exception as error:
        return f"Unable to process CSV: {error}"


if __name__ == "__main__":
    app.run(debug=True)
