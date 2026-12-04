# Water-Potability-Prediction
Water Potability Prediction Using Machine Learning
# Water Potability Prediction Using Machine Learning

## Project Overview
This project uses Machine Learning techniques to predict whether water is potable (suitable for drinking) based on its physicochemical properties.

## Internship Details
- **Project ID:** AI-ML-066
- **Organization:** Data Alcott Systems
- **Domain:** Artificial Intelligence and Machine Learning
- **Student Code:** DAS015518

## Dataset
The dataset contains 3,276 records and 9 input features, with a binary target variable named `Potability`.

Some features contain missing values, which are handled during preprocessing.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Seaborn
- Flask
- Joblib

## Machine Learning Models
- Extra Trees Classifier
- Random Forest Classifier
- Gradient Boosting Classifier

## Model Evaluation

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---:|---:|---:|
| Extra Trees | 66.16% | 47.14% | 67.02% |
| Random Forest | 63.72% | 48.26% | 67.05% |
| Gradient Boosting | 62.80% | 53.79% | 66.12% |

These are the verified test-set results supplied for the project. The models did not achieve the 95% target.

## Installation

Clone the repository:

```bash
git clone https://github.com/sushmitakotapati/Water-Potability-Prediction.git
cd Water-Potability-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
python app.py
```

Open the local Flask address displayed in the terminal to access the application.

## Project Structure

```text
Water-Potability-Prediction/
├── app.py
├── requirements.txt
├── download_dataset.py
├── inspect_dataset.py
├── dataset/
├── models/
├── src/
└── templates/
```

## Limitations
- Model performance is moderate and does not meet the 95% target.
- Predictions are for educational purposes only.
- This application must not be used as a substitute for certified laboratory water-quality testing.

## Author
**Kotapati Sushmitha Reddy**
