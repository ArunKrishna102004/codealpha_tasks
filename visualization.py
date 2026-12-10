import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc
)

# ==========================================
# 1. LOAD PREPROCESSED DATA
# ==========================================

data = joblib.load('Data/processed_data.pkl')

X_train = data['X_train']
X_test = data['X_test']

y_train = data['y_train']
y_test = data['y_test']

os.makedirs('Results', exist_ok=True)

sns.set_theme(style="whitegrid")

print("\n======================================")
print("     CREDIT SCORING VISUALIZATION")
print("======================================")


# ==========================================
# 2. CREDIT RISK DISTRIBUTION
# ==========================================

print("\nGenerating Credit Risk Distribution...")

credit_distribution = pd.concat(
    [y_train, y_test]
).map({
    1: 'Good Credit',
    0: 'Bad Credit'
}).value_counts()

plt.figure(figsize=(8, 6))

plt.pie(
    credit_distribution,
    labels=credit_distribution.index,
    autopct='%1.1f%%',
    startangle=90
)

plt.title('Credit Risk Distribution')

plt.savefig(
    'Results/credit_risk_distribution.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# ==========================================
# 3. TRAIN MACHINE LEARNING MODELS
# ==========================================

print("\nTraining Models for Visualization...")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),

    'Decision Tree': DecisionTreeClassifier(
        random_state=42
    ),

    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = {}
trained_models = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    results[name] = accuracy * 100

    trained_models[name] = model

    print(f"{name}: {accuracy * 100:.2f}%")


# ==========================================
# 4. MODEL ACCURACY COMPARISON
# ==========================================

print("\nGenerating Model Accuracy Comparison...")

plt.figure(figsize=(9, 6))

plt.bar(
    results.keys(),
    results.values()
)

plt.title('Machine Learning Model Accuracy Comparison')

plt.xlabel('Machine Learning Algorithms')

plt.ylabel('Accuracy (%)')

plt.ylim(0, 100)

plt.xticks(rotation=15)

for index, value in enumerate(results.values()):

    plt.text(
        index,
        value + 1,
        f'{value:.2f}%',
        ha='center'
    )

plt.tight_layout()

plt.savefig(
    'Results/model_accuracy_comparison.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

print("\nGenerating Random Forest Confusion Matrix...")

best_model = trained_models['Random Forest']

y_pred = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Bad Credit', 'Good Credit'],
    yticklabels=['Bad Credit', 'Good Credit']
)

plt.title('Random Forest Confusion Matrix')

plt.xlabel('Predicted Class')

plt.ylabel('Actual Class')

plt.savefig(
    'Results/confusion_matrix.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# ==========================================
# 6. ROC CURVE COMPARISON
# ==========================================

print("\nGenerating ROC Curves...")

plt.figure(figsize=(9, 6))

for name, model in trained_models.items():

    y_probability = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f'{name} (AUC = {roc_auc:.2f})'
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle='--',
    label='Random Classifier'
)

plt.title('ROC Curve Comparison')

plt.xlabel('False Positive Rate')

plt.ylabel('True Positive Rate')

plt.legend()

plt.savefig(
    'Results/roc_curve_comparison.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# ==========================================
# 7. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

print("\nGenerating Feature Importance...")

feature_importance = pd.DataFrame({

    'Feature': X_train.columns,

    'Importance': best_model.feature_importances_

})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

top_features = feature_importance.head(15)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=top_features,
    x='Importance',
    y='Feature'
)

plt.title('Top 15 Important Features - Random Forest')

plt.xlabel('Feature Importance')

plt.ylabel('Features')

plt.tight_layout()

plt.savefig(
    'Results/feature_importance.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# ==========================================
# 8. SAVE FEATURE IMPORTANCE
# ==========================================

feature_importance.to_csv(
    'Results/feature_importance.csv',
    index=False
)


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\n======================================")
print("       VISUALIZATION COMPLETED")
print("======================================")

print("\nGenerated Files:")

for file in os.listdir('Results'):

    print("-", file)

print("\nAll visualizations saved in Results folder!")