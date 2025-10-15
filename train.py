import pandas as pd
from sklearn.model_selection import train_test_split 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import accuracy_score 
import joblib 
df = pd.read_csv("chinna.csv").dropna() 
df.to_csv("new.csv") 
features = ['Call Failure', 'Complains', 'Subscription Length', 'Charge Amount', 'Seconds of Use', 'Frequency of use', 'Frequency of SMS', 'Distinct Called Numbers', 'Age Group', 'Tariff Plan', 'Status', 'Age', 'Customer Value' ] 
X = df[features] 
y = df['Churn'] 
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42) 
scaler = StandardScaler() 
x_train_scaled = scaler.fit_transform(x_train) 
x_test_scaled = scaler.transform(x_test) 
model = RandomForestClassifier() 
model.fit(x_train_scaled, y_train) 
y_pred = model.predict(x_test_scaled) 
print("Accuracy:", accuracy_score(y_test, y_pred)) 
joblib.dump(model, 'churn.pkl') 
joblib.dump(scaler, 'scaler1.pkl') 
joblib.dump(features, 'features.pkl')