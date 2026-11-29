
from flask import Flask, render_template, request
import pickle
import pandas as pd
from huggingface_hub import hf_hub_download

app = Flask(__name__)

# ==========================================
# Hugging Face Model Configuration
# ==========================================

REPO_ID = "Rajapandi7/hmis-op-noshow-model"

# Download trained ML model
model_path = hf_hub_download(
    repo_id=REPO_ID,
    filename="models/no_show_model.pkl"
)

# Download model configuration
config_path = hf_hub_download(
    repo_id=REPO_ID,
    filename="models/model_config.pkl"
)

# ==========================================
# Load Trained ML Model
# ==========================================

with open(model_path, "rb") as file:
    model = pickle.load(file)

# Load model configuration
with open(config_path, "rb") as file:
    model_config = pickle.load(file)

selected_features = model_config["selected_features"]
threshold = model_config["threshold"]

print("Model loaded successfully!")
print("Selected Features:", selected_features)
print("Threshold:", threshold)


# ==========================================
# Flask Home Route
# ==========================================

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

            # ==================================
            # Input Validation
            # ==================================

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

            # ==================================
            # Prepare Patient Data
            # ==================================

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

            # ==================================
            # ML Prediction
            # ==================================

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


# ==========================================
# Application Entry Point
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)
