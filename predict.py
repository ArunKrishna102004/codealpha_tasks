import joblib
import pandas as pd
import os

# ==========================================
# 1. LOAD SAVED OBJECTS
# ==========================================

data = joblib.load('Data/processed_data.pkl')

model = joblib.load(
    'Models/best_credit_scoring_model.pkl'
)

encoder = data['encoder']
scaler = data['scaler']

numerical_cols = data['numerical_cols']
categorical_cols = data['categorical_cols']
feature_columns = data['feature_columns']

print("\n===================================")
print("      CREDIT RISK PREDICTION")
print("===================================")


# ==========================================
# 2. GET CUSTOMER DETAILS
# ==========================================

print("\nEnter Customer Financial Details:\n")

customer = {}

# Numerical inputs
for column in numerical_cols:

    value = float(input(f"Enter {column}: "))

    customer[column] = value


# Categorical inputs
print("\nEnter Categorical Details:")

for column in categorical_cols:

    value = input(f"Enter {column}: ")

    customer[column] = value


# ==========================================
# 3. CREATE DATAFRAME
# ==========================================

customer_df = pd.DataFrame([customer])

# Separate numerical and categorical data
numerical_data = customer_df[numerical_cols]

categorical_data = customer_df[categorical_cols]


# ==========================================
# 4. APPLY ENCODING
# ==========================================

encoded_data = encoder.transform(categorical_data)

encoded_df = pd.DataFrame(
    encoded_data,
    columns=encoder.get_feature_names_out(categorical_cols)
)


# ==========================================
# 5. APPLY FEATURE SCALING
# ==========================================

scaled_data = scaler.transform(numerical_data)

scaled_df = pd.DataFrame(
    scaled_data,
    columns=numerical_cols
)


# ==========================================
# 6. COMBINE FEATURES
# ==========================================

final_data = pd.concat(
    [scaled_df, encoded_df],
    axis=1
)

final_data = final_data.reindex(
    columns=feature_columns,
    fill_value=0
)


# ==========================================
# 7. MAKE PREDICTION
# ==========================================

prediction = model.predict(final_data)[0]

probability = model.predict_proba(final_data)[0]


# ==========================================
# 8. DISPLAY RESULT
# ==========================================

print("\n===================================")
print("         PREDICTION RESULT")
print("===================================")

if prediction == 1:

    print("Credit Risk: GOOD CREDIT")

else:

    print("Credit Risk: BAD CREDIT")

print("\nPrediction Probabilities:")

print(
    f"Good Credit: {probability[1] * 100:.2f}%"
)

print(
    f"Bad Credit: {probability[0] * 100:.2f}%"
)

print("\n===================================")