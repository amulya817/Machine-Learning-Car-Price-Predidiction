from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model
model = pickle.load(open('model/car_model.pkl', 'rb'))

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        data = {
            'Car_Name': request.form['car_name'],
            'Year': int(request.form['year']),
            'Present_Price': float(request.form['present_price']),
            'Kms_Driven': int(request.form['kms_driven']),
            'Fuel_Type': request.form['fuel_type'],
            'Seller_Type': request.form['seller_type'],
            'Transmission': request.form['transmission'],
            'Owner': int(request.form['owner'])
        }

        input_df = pd.DataFrame([data])
        prediction = model.predict(input_df)[0]
        prediction = round(prediction, 2)

    return render_template('index.html', prediction=prediction)
    
if __name__ == '__main__':
    app.run(debug=True)
