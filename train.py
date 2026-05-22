import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Load data
df = pd.read_csv('diabetes.csv')

# Drop duplicates
df.drop_duplicates(inplace=True)

# Encode gender
df = pd.get_dummies(df, columns=['gender', 'smoking_history'])

# Scale numerical columns
scaler = StandardScaler()
df[['age','bmi','HbA1c_level','blood_glucose_level']] = scaler.fit_transform(
    df[['age','bmi','HbA1c_level','blood_glucose_level']]
)

# Split
y = df['diabetes']
X = df.drop('diabetes', axis=1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
xgb = XGBClassifier(
    scale_pos_weight=3,
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)
xgb.fit(X_train, y_train)

# Save
with open('classifier.pkl', 'wb') as f:
    pickle.dump(xgb, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Model saved! ✅")