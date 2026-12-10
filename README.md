# Credit Scoring Model

## Project Overview
This project uses Machine Learning algorithms to predict whether a customer has good or bad credit risk based on historical financial information.

Developed as part of the CodeAlpha Machine Learning Internship.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Dataset
- German Credit Dataset (UCI Machine Learning Repository)
- Total records: 1,000
- Input features: 20
- Good credit records: 700
- Bad credit records: 300

## Project Workflow
1. Data collection and exploration
2. Data cleaning and preprocessing
3. Handling categorical features using One-Hot Encoding
4. Numerical feature scaling using StandardScaler
5. Train-test split (80:20)
6. Machine Learning model training
7. Model evaluation and comparison
8. Visualization and feature importance analysis
9. Credit risk prediction

## Machine Learning Algorithms
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Model Performance

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 70.50% |
| Decision Tree | 67.50% |
| Random Forest | 74.50% |

**Best Performing Model:** Random Forest Classifier

## Evaluation
The Random Forest model achieved:
- Accuracy: 74.50%
- Precision: 78.34%
- Recall: 87.86%
- F1 Score: 82.83%
- ROC-AUC: 78.52%

The confusion matrix and ROC curves are included in the Results folder.

Note: These metrics use Good Credit as the positive class. This project is an educational ML demonstration, not a production-ready lending or financial decision system.

## Visualizations
The Results folder contains:
- Credit Risk Distribution
- Model Accuracy Comparison
- Confusion Matrix
- ROC Curve Comparison
- Random Forest Feature Importance
- Feature Importance CSV

## Project Structure

```text
Credit_Scoring_Model/
│
├── Data/
│   ├── german.data
│   └── processed_data.pkl
│
├── Models/
│   └── best_credit_scoring_model.pkl
│
├── Results/
│   ├── credit_risk_distribution.png
│   ├── model_accuracy_comparison.png
│   ├── confusion_matrix.png
│   ├── roc_curve_comparison.png
│   ├── feature_importance.png
│   └── feature_importance.csv
│
├── data_preprocessing.py
├── model_training.py
├── visualization.py
├── predict.py
└── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/CodeAlpha_CreditScoringModel.git
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### 3. Run preprocessing

```bash
python data_preprocessing.py
```

### 4. Train the models

```bash
python model_training.py
```

### 5. Generate visualizations

```bash
python visualization.py
```

### 6. Predict credit risk

```bash
python predict.py
```

## Internship
CodeAlpha Machine Learning Internship — 2026