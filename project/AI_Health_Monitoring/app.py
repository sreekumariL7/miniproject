from flask import Flask, render_template, request, redirect, url_for, session, send_file
import random
import string
import pandas as pd
import joblib
import io
import csv
import os
from datetime import datetime  # Correct import

# Function to generate CAPTCHA
def generate_captcha():
    return ''.join(random.choices(string.ascii_uppercase + string.digits, k=5))

app = Flask(__name__)

app.secret_key = 'your_secret_key'  # Add this line if you haven't

# Load models
vital_model = joblib.load("C:/Users/akula/Desktop/project/AI_Health_Monitoring/models/vital_model.pkl")
symptom_model = joblib.load("C:/Users/akula/Desktop/project/AI_Health_Monitoring/models/symptom_model.pkl")
vectorizer = joblib.load("C:/Users/akula/Desktop/project/AI_Health_Monitoring/models/vectorizer.pkl")


# Route: Show login page
@app.route('/')
def login_page():
    captcha = generate_captcha()
    session['captcha'] = captcha
    return render_template('login.html', captcha=captcha)


@app.route('/login', methods=['POST'])
def login():
    name = request.form['name']
    email = request.form['email']
    captcha_input = request.form['captcha_input'].strip()
    actual_captcha = session.get('captcha', '')

    # Compare both in uppercase to avoid case mismatch
    if captcha_input.upper() != actual_captcha.upper():
        captcha = generate_captcha()
        session['captcha'] = captcha
        return render_template('login.html', error="Incorrect CAPTCHA", captcha=captcha)

    # Save user details in session and clear history to avoid mixing data between users
    session['name'] = name
    session['email'] = email
    session['history'] = []  # Clear the history for each new session

    return redirect(url_for('dashboard'))


# Route: Dashboard
@app.route('/dashboard')
def dashboard():
    if 'name' not in session:
        return redirect(url_for('login_page'))
    return render_template('dashboard.html', name=session['name'])


# Route: Vital Sign Input Form
@app.route('/vital_input')
def vital_input():
    return render_template('vital_input.html')


@app.route('/predict', methods=['POST'])
def predict_vitals():
    # Ensure the form inputs are provided
    heart_rate = request.form.get('heart_rate')
    oxygen_level = request.form.get('oxygen_level')
    systolic = request.form.get('systolic')
    diastolic = request.form.get('diastolic')

    # Validate if all fields are filled
    if not heart_rate or not oxygen_level or not systolic or not diastolic:
        return "Please fill in all the fields."

    try:
        heart_rate = float(heart_rate)
        oxygen_level = float(oxygen_level)
        systolic = int(systolic)
        diastolic = int(diastolic)
    except ValueError:
        return "Please enter valid numerical values for all fields."

    # Prepare the input data for prediction
    X = pd.DataFrame([[heart_rate, oxygen_level, systolic, diastolic]],
                     columns=['heart_rate', 'oxygen_level', 'systolic', 'diastolic'])

    # Predict using the model
    prediction = vital_model.predict(X)[0]

    # Format the result
    prediction_result = "Normal ✅" if prediction == "Normal" else "Alert 🚨"

    # Create a history entry for the current session
    history_entry = {
        'type': 'Vital Sign',
        'heart_rate': heart_rate,
        'oxygen_level': oxygen_level,
        'systolic': systolic,
        'diastolic': diastolic,
        'prediction': prediction_result,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    # Append to session history (overwrites any existing history)
    session['history'] = [history_entry]
    session.modified = True  # Required to indicate session change

    # Save the current entry to CSV (optional)
    entry_df = pd.DataFrame([history_entry])
    entry_df.to_csv('history.csv', mode='a', header=not os.path.exists('history.csv'), index=False)

    return render_template('prediction_result.html', result=history_entry)


# Route: Symptom Checker Form
@app.route('/symptom_input')
def symptom_input():
    symptoms_list = [
        'itching', 'skin_rash', 'nodal_skin_eruptions',
        'continuous_sneezing', 'shivering', 'chills',
        'joint_pain', 'stomach_pain', 'acidity',
        'ulcers_on_tongue', 'muscle_wasting'
    ]
    return render_template('symptom_input.html', symptoms=symptoms_list)


@app.route('/predict_symptom', methods=['POST'])
def predict_symptom():
    if request.method == 'POST':
        symptoms = request.form.getlist('symptom_input')
        prediction_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if not symptoms:
            return "No symptoms selected. Please go back and select at least one."

        input_text = ' '.join(symptoms)
        input_vector = vectorizer.transform([input_text])
        prediction = symptom_model.predict(input_vector)[0]

        # Create a history entry for symptoms prediction
        history_entry = {
            'type': 'Symptom Check',
            'symptoms': symptoms,
            'prediction': prediction,
            'timestamp': prediction_time
        }

        # Save to session history
        session['history'].append(history_entry)
        session.modified = True

        # Optionally save to CSV
        history_df = pd.DataFrame(session['history'])
        history_df.to_csv('history.csv', mode='a', header=not os.path.exists('history.csv'), index=False)

        return render_template('symptom_prediction_result.html', result=history_entry)


@app.route('/history')
def view_history():
    history = session.get('history', [])

    if not history:
        return "No history available."

    return render_template('history.html', history=history)


@app.route('/download_history')
def download_history():
    history = session.get('history', [])

    if not history:
        return "No history available for download."

    # Convert history to DataFrame
    history_df = pd.DataFrame(history)

    # Create an in-memory buffer to store the CSV
    output = io.BytesIO()
    history_df.to_csv(output, index=False)
    output.seek(0)

    return send_file(output, mimetype='text/csv', as_attachment=True, download_name='prediction_history.csv')


# Route: Logout
@app.route('/logout')
def logout():
    session.clear()  # Clear session to ensure no shared data between users
    return redirect(url_for('login_page'))


if __name__ == '__main__':
    app.run(debug=True)
