from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.metrics import AUC
import numpy as np
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import pickle
import pandas as pd
import logging
from logging.handlers import RotatingFileHandler

from joblib import dump, load

logging.basicConfig(
    level=logging.DEBUG,  # Set the logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    format='%(asctime)s - %(levelname)s - %(message)s',  # Log format
    handlers=[
        logging.StreamHandler(),  # Log to console
        RotatingFileHandler("app.log", maxBytes=1000000, backupCount=5)  # 1MB per file, 5 backups
    ]
)

app = Flask(__name__)

app.debug = True

dependencies = {
    'auc_roc': AUC
}


try:
    random = pickle.load(open('result_random.pkl', 'rb'))
except FileNotFoundError:
    logging.error("Random Forest model file not found.")
    random = None

try:
    decision = load('result_decision.joblib')
except FileNotFoundError:
    print("Error: Decision Tree model file not found.")
    decision = None


 

@app.route("/")
@app.route("/index")
def index():
	return render_template('index.html')
    
@app.route("/login")
def login():
	return render_template('login.html')   
    


@app.route("/chart")
def chart():
	return render_template('chart.html') 

@app.route("/performance")
def performance():
	return render_template('performance.html')  	

@app.route('/upload')
def upload():
    return render_template('upload.html')  
@app.route('/preview', methods=['GET', 'POST'])
def preview():
    if request.method == 'POST':
        file = request.files['datasetfile']
        if not file.filename.endswith('.csv'):
            logging.error("Invalid file type uploaded. Only CSV files are allowed.")
            return "Please upload a valid CSV file."
        try:
            df = pd.read_csv(file)
            return render_template("preview.html", df_view=df)
        except Exception as e:
            return f"An error occurred while processing the file: {str(e)}"
    return "Please upload a dataset using the form."





@app.route('/prediction', methods = ['GET', 'POST'])
def prediction():
    return render_template('prediction.html')





@app.route('/predict', methods=["POST"])
def predict():
    try:
        # Collect form data with default values for missing inputs
        sample_data = [
            request.form.get('notice', 0),
            request.form.get('concentrate', 0),
            request.form.get('easy', 0),
            request.form.get('switch', 0),
            request.form.get('read', 0),
            request.form.get('listening', 0),
            request.form.get('difficult', 0),
            request.form.get('categories', 0),
            request.form.get('face', 0),
            request.form.get('people', 0),
            request.form.get('age', 0),
            request.form.get('gender', 0),
            request.form.get('ethnicity', 0),
            request.form.get('jundice', 0),
            request.form.get('austim', 0),
            request.form.get('contry_of_res', 0),
            request.form.get('used_app_before', 0),
            request.form.get('age_desc', 0),
            request.form.get('relation', 0)
        ]

        # Convert inputs to floats
        int_feature = [float(i) for i in sample_data]

        # Reshape the data for prediction
        ex1 = np.array(int_feature).reshape(1, -1)

        logging.debug(f"Sample data: {sample_data}")
        logging.debug(f"Converted features: {int_feature}")
        logging.debug(f"Reshaped input: {ex1}")

       
        # Select model and predict
        model = request.form['model']
        if model == 'RandomForestClassifier' and random:
            result_prediction = random.predict(ex1)
        elif model == 'decision' and decision:
            result_prediction = decision.predict(ex1)
        else:
            return "Invalid model selected or model not loaded."

        return render_template('prediction.html', prediction_text=result_prediction[0], model=model)

    except Exception as e:
        logging.exception("An error occurred during prediction.")
        return f"An error occurred: {str(e)}"

@app.route('/performances')
def performances():
	return render_template('performances.html')   
	

	
if __name__ =='__main__':
	app.run(debug = True)







