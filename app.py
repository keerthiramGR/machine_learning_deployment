
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load trained files
model = joblib.load("logistic_regression_model.joblib")
preprocessor = joblib.load("preprocessor.joblib")


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "Diabetes Prediction API is running"
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        required_columns = [
            "gender",
            "age",
            "hypertension",
            "heart_disease",
            "smoking_history",
            "bmi",
            "HbA1c_level",
            "blood_glucose_level"
        ]

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON input"}), 400

        missing = [col for col in required_columns if col not in data]

        if missing:
            return jsonify({
                "error": "Missing input fields",
                "missing_fields": missing
            }), 400

        input_df = pd.DataFrame([data])[required_columns]

        processed_data = preprocessor.transform(input_df)

        prediction = model.predict(processed_data)[0]
        probability = model.predict_proba(processed_data)[0][1]

        return jsonify({
            "diabetes_prediction": int(prediction),
            "result": "Diabetic" if prediction == 1 else "Non-Diabetic",
            "probability": round(float(probability), 4)
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
