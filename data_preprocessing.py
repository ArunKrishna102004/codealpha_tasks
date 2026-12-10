import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import joblib
import os

# ==========================================
# 1. LOAD DATASET
# ==========================================

columns = [
    'checking_account',
    'duration',
    'credit_history',
    'purpose',
    'credit_amount',
    'savings_account',
    'employment_since',
    'installment_rate',
    'personal_status_sex',
    'other_debtors',
    'present_residence_since',
    'property',
    'age',
    'other_installment_plans',
    'housing',
    'existing_credits',
    'job',
    'people_liable',
    'telephone',
    'foreign_worker',
    'credit_risk'
]

df = pd.read_csv(
    'Data/german.data',
    sep=r'\s+',
    header=None,
    names=columns
)


# ==========================================
# 2. DATASET INSPECTION
# ==========================================

print("First Five Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nDataset Shape:")
print(df.shape)

print("\nStatistical Summary:")
print(df.describe())

print("\nCredit Risk Distribution:")
print(df['credit_risk'].value_counts())


# ==========================================
# 3. DATA QUALITY CHECKS
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())


# ==========================================
# 4. IDENTIFY DATA TYPES
# ==========================================

numerical_columns = df.select_dtypes(
    include=['number']
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=['object', 'str', 'category']
).columns.tolist()

print("\nNumerical Columns:")
print(numerical_columns)

print("\nCategorical Columns:")
print(categorical_columns)


# ==========================================
# 5. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=['credit_risk'])
y = df['credit_risk']

# Identify input feature columns
numerical_cols = X.select_dtypes(
    include=['number']
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=['object', 'str', 'category']
).columns.tolist()

print("\nInput Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nNumerical Input Features:")
print(numerical_cols)

print("\nCategorical Input Features:")
print(categorical_cols)


# ==========================================
# 6. TARGET ENCODING
# ==========================================

# 1 = Good Credit
# 0 = Bad Credit

y = y.map({
    1: 1,
    2: 0
})


# ==========================================
# 7. TRAIN-TEST SPLITTING
# ==========================================

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train_raw.shape)
print("Testing Data Shape:", X_test_raw.shape)


# ==========================================
# 8. ONE-HOT ENCODING
# ==========================================

encoder = OneHotEncoder(
    handle_unknown='ignore',
    sparse_output=False
)

# Fit encoder on training data
X_train_encoded = encoder.fit_transform(
    X_train_raw[categorical_cols]
)

# Transform testing data
X_test_encoded = encoder.transform(
    X_test_raw[categorical_cols]
)


# ==========================================
# 9. CREATE ENCODED DATAFRAMES
# ==========================================

encoded_columns = encoder.get_feature_names_out(
    categorical_cols
)

train_encoded_df = pd.DataFrame(
    X_train_encoded,
    columns=encoded_columns,
    index=X_train_raw.index
)

test_encoded_df = pd.DataFrame(
    X_test_encoded,
    columns=encoded_columns,
    index=X_test_raw.index
)


# ==========================================
# 10. COMBINE NUMERICAL AND CATEGORICAL DATA
# ==========================================

X_train = pd.concat(
    [
        X_train_raw[numerical_cols],
        train_encoded_df
    ],
    axis=1
)

X_test = pd.concat(
    [
        X_test_raw[numerical_cols],
        test_encoded_df
    ],
    axis=1
)


# ==========================================
# 11. FINAL DATASET SUMMARY
# ==========================================

print("\n========== FINAL DATASET SUMMARY ==========")

print("\nTraining Features Shape:")
print(X_train.shape)

print("\nTesting Features Shape:")
print(X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\nFirst Five Training Records:")
print(X_train.head())

print("\nData Preprocessing Completed Successfully!")
from sklearn.preprocessing import StandardScaler

# Initialize StandardScaler
scaler = StandardScaler()

# Scale numerical features
X_train[numerical_cols] = scaler.fit_transform(
    X_train[numerical_cols]
)

# Transform testing data using training statistics
X_test[numerical_cols] = scaler.transform(
    X_test[numerical_cols]
)

print("\n========== FEATURE SCALING ==========")

print("\nScaled Training Features:")
print(X_train[numerical_cols].head())

print("\nScaled Testing Features:")
print(X_test[numerical_cols].head())

print("\nFeature Scaling Completed Successfully!")
# ==========================================
# ==========================================
# 12. SAVE PREPROCESSED DATA
# ==========================================

os.makedirs('Data', exist_ok=True)

joblib.dump(
    {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'encoder': encoder,
        'scaler': scaler,
        'numerical_cols': numerical_cols,
        'categorical_cols': categorical_cols,
        'feature_columns': X_train.columns.tolist()
    },
    'Data/processed_data.pkl'
)

print("\nProcessed data and preprocessing objects saved successfully!")