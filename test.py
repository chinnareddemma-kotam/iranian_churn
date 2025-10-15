import joblib
import pandas as pd

# Load saved objects
model = joblib.load('churn.pkl')
scaler = joblib.load('scaler1.pkl')
features = joblib.load('features.pkl')

# Collect user input safely
def get_float_input(prompt):
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Please enter a valid number.")

input_data = {
    'Call  Failure': get_float_input("Call Failure: "),
    'Complains': get_float_input("Complains: "),
    'Subscription  Length': get_float_input("Subscription Length: "),
    'Charge  Amount': get_float_input("Charge Amount: "),
    'Seconds of Use': get_float_input("Seconds of Use: "),
    'Frequency of use': get_float_input("Frequency of Use: "),
    'Frequency of SMS': get_float_input("Frequency of SMS: "),
    'Distinct Called Numbers': get_float_input("Distinct Called Numbers: "),
    'Age Group': get_float_input("Age Group: "),
    'Tariff Plan': get_float_input("Tariff Plan: "),
    'Status': get_float_input("Status: "),
    'Age': get_float_input("Age: "),
    'Customer Value': get_float_input("Customer Value: ")
}

# Convert to DataFrame
new_df = pd.DataFrame([input_data])

# Check that columns match features
missing_cols = [col for col in features if col not in new_df.columns]
extra_cols = [col for col in new_df.columns if col not in features]

if missing_cols:
    print("Missing columns:", missing_cols)
if extra_cols:
    print("Extra columns:", extra_cols)

# Reorder columns to match training
new_df = new_df[features]

# Scale input
x_new_scaled = scaler.transform(new_df)
#print("Scaled input values:", x_new_scaled)

# Predict
prediction = model.predict(x_new_scaled)
probabilities = model.predict_proba(x_new_scaled)[0]

# Output result
print(f"Prediction: {'Customer will Churn' if prediction[0]==1 else 'Customer will Not Churn'}")

