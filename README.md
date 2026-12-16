# Diabetes Prediction using Logistic Regression

An educational machine-learning project that uses the Pima Indians Diabetes Dataset to demonstrate binary classification with Logistic Regression.

> **Medical disclaimer:** This notebook is for learning purposes only. It is not a medical device, diagnostic tool, or substitute for a qualified healthcare professional. A model output must not be used to diagnose diabetes or make treatment decisions.

## Dataset

- **Dataset:** Pima Indians Diabetes Dataset
- **CSV source:** https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
- **Rows:** 768
- **Features:** 8 numerical measurements
- **Target:** `Outcome` (0 or 1)

| Feature | Description |
|---|---|
| `Pregnancies` | Number of times pregnant |
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin fold thickness (mm) |
| `Insulin` | 2-hour serum insulin (mu U/ml) |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Diabetes pedigree function |
| `Age` | Age in years |
| `Outcome` | Dataset class: 1 or 0 |

## Project workflow

1. Load the dataset and inspect its structure.
2. Check the target distribution and data quality.
3. Treat zero values in selected medical measurement columns as missing values; zero pregnancies remains valid.
4. Split into training and testing sets using stratification.
5. Impute missing values and standardize features inside a scikit-learn Pipeline.
6. Train Logistic Regression.
7. Evaluate accuracy, ROC-AUC, classification report and confusion matrix.
8. Run an example prediction using a DataFrame with the same feature names as the training data.

## Setup

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/sanjay-balaji-g/Diabetes-prediction.git
cd Diabetes-prediction
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Activate on macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the notebook:

```bash
jupyter notebook
```

Open `Diabetes_Prediction.ipynb`.

## Improvements in this version

- Fixed the feature-name warning by passing a DataFrame to prediction.
- Used stratified train/test splitting.
- Standardized numerical features for Logistic Regression.
- Handled selected zero-coded measurement values as missing using median imputation.
- Kept imputation and scaling inside a Pipeline to avoid fitting preprocessing on test data.
- Added ROC-AUC, classification report and ROC curve.
- Increased the Logistic Regression iteration limit.
- Added a medical-use disclaimer.

## Important limitations

The Pima dataset is a specific historical dataset and may not represent other populations or current clinical practice. The model has not been clinically validated. Accuracy and probability outputs are dataset-specific model metrics, not an individual's medical risk or diagnosis. Do not use this project for real patient screening or care.

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Author

Sanjay Balaji
