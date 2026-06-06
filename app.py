from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Model load karo
model = joblib.load('best_churn_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form

        input_df = pd.DataFrame({
            'Gender':          [data['gender']],
            'ContractType':    [data['contract_type']],
            'InternetService': [data['internet_service']],
            'TechSupport':     [data['tech_support']],
            'Tenure':          [int(data['tenure'])],
            'MonthlyCharges':  [float(data['monthly_charges'])]
        })

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]

        result = {
            'prediction': int(prediction),
            'churn_prob': round(float(probability[1]) * 100, 2),
            'no_churn_prob': round(float(probability[0]) * 100, 2),
            'label': 'Churn' if prediction == 1 else 'No Churn'
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)