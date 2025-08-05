
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

data = pd.read_csv('C:\\Users\\akula\\Desktop\\project\\AI_Health_Monitoring\\data\\vital_dataset.csv') 

# Step 2: Split 'blood_pressure' into 'systolic' and 'diastolic'
data[['systolic', 'diastolic']] = data['blood_pressure'].str.split('/', expand=True)
data['systolic'] = data['systolic'].astype(int)
data['diastolic'] = data['diastolic'].astype(int)

# Step 3: Select features and target
X = data[['heart_rate', 'oxygen_level', 'systolic', 'diastolic']]
y = data['status']  # normal or alert

# Step 4: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Build and train the model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Step 6: Save the model
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(model, 'models/vital_model.pkl')

print("Vital model trained and saved successfully!")




