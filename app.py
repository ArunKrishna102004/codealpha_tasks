from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# ==========================================
# 1. LOAD MODEL AND PREPROCESSING OBJECTS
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


# ==========================================
# 2. CATEGORICAL OPTIONS
# ==========================================

categories = {

    'checking_account': {
        'A11': 'Below 0 DM',
        'A12': '0 to below 200 DM',
        'A13': '200 DM or more',
        'A14': 'No checking account'
    },

    'credit_history': {
        'A30': 'No credits taken / all paid',
        'A31': 'All credits paid back',
        'A32': 'Existing credits paid duly',
        'A33': 'Past payment delays',
        'A34': 'Critical credit history'
    },

    'purpose': {
        'A40': 'New car',
        'A41': 'Used car',
        'A42': 'Furniture or equipment',
        'A43': 'Radio or television',
        'A44': 'Domestic appliances',
        'A45': 'Repairs',
        'A46': 'Education',
        'A47': 'Vacation',
        'A48': 'Retraining',
        'A49': 'Business',
        'A410': 'Other'
    },

    'savings_account': {
        'A61': 'Below 100 DM',
        'A62': '100 to below 500 DM',
        'A63': '500 to below 1000 DM',
        'A64': '1000 DM or more',
        'A65': 'Unknown / no savings'
    },

    'employment_since': {
        'A71': 'Unemployed',
        'A72': 'Less than 1 year',
        'A73': '1 to 4 years',
        'A74': '4 to 7 years',
        'A75': '7 years or more'
    },

    'personal_status_sex': {
        'A91': 'Male - divorced / separated',
        'A92': 'Female - divorced / married',
        'A93': 'Male - single',
        'A94': 'Male - married / widowed',
        'A95': 'Female - single'
    },

    'other_debtors': {
        'A101': 'None',
        'A102': 'Co-applicant',
        'A103': 'Guarantor'
    },

    'property': {
        'A121': 'Real estate',
        'A122': 'Building society savings / life insurance',
        'A123': 'Car or other property',
        'A124': 'Unknown / no property'
    },

    'other_installment_plans': {
        'A141': 'Bank',
        'A142': 'Stores',
        'A143': 'None'
    },

    'housing': {
        'A151': 'Rent',
        'A152': 'Own house',
        'A153': 'Free accommodation'
    },

    'job': {
        'A171': 'Unemployed / unskilled non-resident',
        'A172': 'Unskilled resident',
        'A173': 'Skilled employee / official',
        'A174': 'Management / self-employed / highly qualified'
    },

    'telephone': {
        'A191': 'No telephone',
        'A192': 'Registered telephone'
    },

    'foreign_worker': {
        'A201': 'Yes',
        'A202': 'No'
    }
}


# ==========================================
# 3. NUMERICAL FIELD LABELS
# ==========================================

field_labels = {
    'duration': 'Loan Duration (Months)',
    'credit_amount': 'Credit Amount (DM)',
    'installment_rate': 'Installment Rate (1-4)',
    'present_residence_since': 'Years at Current Residence (Category 1-4)',
    'age': 'Customer Age',
    'existing_credits': 'Existing Credits (1-4)',
    'people_liable': 'Dependents (1-2)'
}

defaults = {
    'duration': 24,
    'credit_amount': 2500,
    'installment_rate': 2,
    'present_residence_since': 3,
    'age': 30,
    'existing_credits': 1,
    'people_liable': 1
}


# ==========================================
# 4. HOME PAGE
# ==========================================

@app.route('/')
def home():

    return render_template(
        'index.html',
        categories=categories,
        numerical_cols=numerical_cols,
        field_labels=field_labels,
        defaults=defaults
    )


# ==========================================
# 5. PREDICTION
# ==========================================

@app.route('/predict', methods=['POST'])
def predict():

    try:

        customer = {}

        # Get numerical inputs
        for column in numerical_cols:

            customer[column] = float(
                request.form[column]
            )

        # Get categorical inputs
        for column in categorical_cols:

            customer[column] = request.form[column]

        customer_df = pd.DataFrame([customer])

        # Separate features
        numerical_data = customer_df[numerical_cols]

        categorical_data = customer_df[categorical_cols]

        # Apply encoding
        encoded_data = encoder.transform(categorical_data)

        encoded_df = pd.DataFrame(
            encoded_data,
            columns=encoder.get_feature_names_out(
                categorical_cols
            )
        )

        # Apply scaling
        scaled_data = scaler.transform(numerical_data)

        scaled_df = pd.DataFrame(
            scaled_data,
            columns=numerical_cols
        )

        # Combine features
        final_data = pd.concat(
            [scaled_df, encoded_df],
            axis=1
        )

        final_data = final_data.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Predict
        prediction = model.predict(final_data)[0]

        probabilities = model.predict_proba(final_data)[0]

        probability_map = dict(
            zip(model.classes_, probabilities)
        )

        good_probability = probability_map.get(1, 0) * 100

        bad_probability = probability_map.get(0, 0) * 100

        if prediction == 1:

            result = 'Good Credit'
            status = 'good'

        else:

            result = 'Bad Credit'
            status = 'bad'

        return render_template(
            'index.html',
            categories=categories,
            numerical_cols=numerical_cols,
            field_labels=field_labels,
            defaults=defaults,
            result=result,
            status=status,
            good_probability=round(good_probability, 2),
            bad_probability=round(bad_probability, 2)
        )

    except Exception as e:

        return render_template(
            'index.html',
            categories=categories,
            numerical_cols=numerical_cols,
            field_labels=field_labels,
            defaults=defaults,
            error=str(e)
        )


# ==========================================
# 6. RUN FLASK APPLICATION
# ==========================================

if __name__ == '__main__':

    app.run(debug=True)