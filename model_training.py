import joblib
import pandas as pd
import os

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD PREPROCESSED DATA
# ==========================================

data = joblib.load('Data/processed_data.pkl')

X_train = data['X_train']
X_test = data['X_test']
y_train = data['y_train']
y_test = data['y_test']

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ==========================================
# 2. INITIALIZE MODELS
# ==========================================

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


# ==========================================
# 3. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
trained_models = {}

for name, model in models.items():

    print("\n================================")
    print("Model:", name)
    print("================================")

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Prediction probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_prob)

    # Display metrics in percentage format
    print("\nModel Performance:")

    print("Accuracy:", f"{accuracy * 100:.2f}%")
    print("Precision:", f"{precision * 100:.2f}%")
    print("Recall:", f"{recall * 100:.2f}%")
    print("F1 Score:", f"{f1 * 100:.2f}%")
    print("ROC-AUC:", f"{roc_auc * 100:.2f}%")

    # Classification report
    print("\nClassification Report:")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    for column in ['precision', 'recall', 'f1-score']:
        report_df[column] = (
            report_df[column] * 100
        ).round(2)

    print(report_df.to_string())

    # Confusion matrix
    print("\nConfusion Matrix:")

    cm = confusion_matrix(y_test, y_pred)

    print(cm)

    # Store results
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'ROC-AUC': roc_auc
    })

    trained_models[name] = model


# ==========================================
# 4. MODEL PERFORMANCE COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

percentage_columns = [
    'Accuracy',
    'Precision',
    'Recall',
    'F1 Score',
    'ROC-AUC'
]

results_df[percentage_columns] = (
    results_df[percentage_columns] * 100
).round(2)

print("\n==========================================")
print("       MODEL PERFORMANCE COMPARISON")
print("==========================================")

print(results_df.to_string(index=False))


# ==========================================
# 5. IDENTIFY BEST MODEL
# ==========================================

best_index = results_df['Accuracy'].idxmax()

best_model_name = results_df.loc[
    best_index, 'Model'
]

best_accuracy = results_df.loc[
    best_index, 'Accuracy'
]

best_model = trained_models[best_model_name]

print("\n==========================================")
print("             BEST MODEL")
print("==========================================")

print("Best Algorithm:", best_model_name)

print("Overall Model Accuracy:", f"{best_accuracy:.2f}%")


# ==========================================
# 6. SAVE BEST MODEL
# ==========================================

os.makedirs('Models', exist_ok=True)

joblib.dump(
    best_model,
    'Models/best_credit_scoring_model.pkl'
)

print("\nBest model saved successfully!")

print("Saved Location: Models/best_credit_scoring_model.pkl")


# ==========================================
# 7. PROJECT COMPLETION
# ==========================================

print("\n==========================================")
print("   CREDIT SCORING MODEL COMPLETED")
print("==========================================")