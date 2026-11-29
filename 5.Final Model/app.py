
from flask import Flask, render_template, request
import pickle
import os
import pandas as pd

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained ML model
model_path = os.path.join(BASE_DIR, "models", "no_show_model.pkl")

with open(model_path, "rb") as file:
    model = pickle.load(file)

# Load model configuration
config_path = os.path.join(BASE_DIR, "models", "model_config.pkl")

with open(config_path, "rb") as file:
    model_config = pickle.load(file)

selected_features = model_config["selected_features"]
threshold = model_config["threshold"]

print("Model loaded successfully!")
print("Selected Features:", selected_features)
print("Threshold:", threshold)


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    probability = None
    error = None

    if request.method == "POST":

        try:
            # Get form values
            age = int(request.form.get("age", ""))
            waiting_days = int(request.form.get("waiting_days", ""))
            scheduled_hour = int(request.form.get("scheduled_hour", ""))
            appointment_weekday = int(request.form.get("appointment_weekday", ""))
            gender = int(request.form.get("gender", ""))
            sms_received = int(request.form.get("sms_received", ""))
            hypertension = int(request.form.get("hypertension", ""))

            # Input validation
            if not 0 <= age <= 120:
                raise ValueError("Age must be between 0 and 120.")

            if waiting_days < 0:
                raise ValueError("Waiting days cannot be negative.")

            if not 0 <= scheduled_hour <= 23:
                raise ValueError("Scheduled hour must be between 0 and 23.")

            if not 0 <= appointment_weekday <= 6:
                raise ValueError("Weekday must be between 0 and 6.")

            if gender not in [0, 1]:
                raise ValueError("Invalid gender value.")

            if sms_received not in [0, 1]:
                raise ValueError("Invalid SMS received value.")

            if hypertension not in [0, 1]:
                raise ValueError("Invalid hypertension value.")

            # Prepare patient data
            patient_data = pd.DataFrame([{
                "Age": age,
                "WaitingDays": waiting_days,
                "ScheduledHour": scheduled_hour,
                "AppointmentWeekday": appointment_weekday,
                "Gender": gender,
                "SMS_received": sms_received,
                "Hipertension": hypertension
            }])

            # Select trained model features
            patient_data = patient_data[selected_features]

            # Predict No-Show probability
            probabilities = model.predict_proba(patient_data)[0]

            class_index = list(model.classes_).index(1)
            probability = probabilities[class_index]

            # Apply configured threshold
            if probability >= threshold:
                prediction = "No-Show"
            else:
                prediction = "Show"

            probability = round(probability * 100, 2)

        except ValueError as e:
            error = str(e)

        except Exception as e:
            error = "Unable to generate prediction. Please check the input values."
            print("Prediction Error:", e)

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
