import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib
import os

# Step 1: Load the symptom dataset
data = pd.read_csv('C:\\Users\\akula\\Desktop\\project\\AI_Health_Monitoring\\data\\symptoms_dataset.csv')

# Step 2: Combine all symptom columns into one single text
symptom_cols = [f'Symptom_{i}' for i in range(1, 18)]  # Symptom_1 to Symptom_17
data[symptom_cols] = data[symptom_cols].fillna('')  # Replace NaN with empty strings
data['combined_symptoms'] = data[symptom_cols].apply(lambda x: ' '.join(x), axis=1)

# Step 3: Prepare inputs and outputs
X = data['combined_symptoms']
y = data['Disease']

# Step 4: Text Vectorization
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Step 5: Train the model
model = MultinomialNB()
model.fit(X_vectorized, y)

# Step 6: Save model and vectorizer
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(model, 'models/symptom_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')

print("✅ Symptom model and vectorizer saved successfully!")



# Check the first few rows of the data

