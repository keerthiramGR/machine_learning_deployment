%%writefile app.py
from flask import Flask, request, jsonify
import pickle
import pandas as pd
import joblib
app = Flask(__name__)
# Save the model and preprocessor using joblib
joblib.dump(model, 'logistic_regression_model.joblib')
joblib.dump(preprocessor, 'preprocessor.joblib')

print("Model and Preprocessor exported successfully as 'logistic_regression_model.joblib' and 'preprocessor.joblib'!")

app = Flask(__name__)

# Load the exported model and preprocessor
with open('logistic_regression_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('preprocessor.pkl', 'rb') as preprocessor_file:
    preprocessor = pickle.load(preprocessor_file)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from the request
        data = request.get_json()
        
        # Convert data into a pandas DataFrame (ensure data matches model columns)
        input_df = pd.DataFrame([data])
        
        # Preprocess the input data
        input_processed = preprocessor.transform(input_df)
        
        # Get prediction and probability
        prediction = model.predict(input_processed)[0]
        probability = model.predict_proba(input_processed)[0][1]
        
        # Return response as JSON
        return jsonify({
            'diabetes_prediction': int(prediction),
            'probability': float(probability)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
