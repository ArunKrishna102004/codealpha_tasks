import joblib

data = joblib.load('Data/processed_data.pkl')

print("Available saved objects:")
for key in data.keys():
    print("-", key)

required_keys = [
    'X_train',
    'X_test',
    'y_train',
    'y_test',
    'encoder',
    'scaler',
    'numerical_cols',
    'categorical_cols',
    'feature_columns'
]

print("\nVerification:")

for key in required_keys:
    if key in data:
        print(f"{key}: Available")
    else:
        print(f"{key}: Missing")