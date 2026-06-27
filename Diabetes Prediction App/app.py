# from flask import Flask, render_template, request
# import pickle
# import numpy as np
# import pandas as pd


# app = Flask(__name__)


# # te = pickle.load(open('Address_te.pkl','rb'))
# scaler=pickle.load(open('scaler.pkl','rb'))
# lr=pickle.load(open('lr.pkl','rb'))

# from flask import Flask, render_template

# app = Flask(__name__)

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/prediction')
# def prediction():
#     return render_template('prediction.html')

# @app.route('/data-info')
# def data_info():
#     return render_template('data_info.html')

# @app.route('/visualization')
# def visualization():
#     return render_template('visualization.html')

# @app.route('/contact')
# def contact():
#     return render_template('contact.html')

# @app.route('/faq')
# def faq():
#     return render_template('faq.html')

# if __name__ == '__main__':
#     app.run(debug=True)

# @app.route('/result', methods=['POST'])
# def result():

#     Age = request.form.get("Age")
#     Age = int(Age)

#     Glucose = request.form.get("Glucose")
#     Glucose = int(Glucose)

#     BloodPressure = request.form.get("BloodPressure")
#     BloodPressure = int(BloodPressure)

#     Insulin = request.form.get("Insulin")
#     Insulin = int(Insulin)

#     BMIs = request.form.get("BMI")
#     BMIs = float(BMIs)

#     SkinThickness = request.form.get("SkinThickness")
#     SkinThickness = int(SkinThickness)

#     DiabetesPedigreeFunction = request.form.get("DiabetesPedigreeFunction")
#     DiabetesPedigreeFunction = float(DiabetesPedigreeFunction)

#     temp_arr=list()
#     temp_arr=temp_arr+[Glucose, BloodPressure, SkinThickness, Insulin, BMIs, DiabetesPedigreeFunction, Age]

#     data=np.array([temp_arr])
#     temp_sc=scaler.transform(data)
#     pred=lr.predict(temp_sc)[0]
#     pred=round(pred, 2)
#     print(temp_arr)     
#     print(temp_sc)   
#     print(pred)

#     if pred==0:
#         res="does not indicate"
#     if pred==1:
#         res="indicates"

#     return render_template('result.html', prediction=res)


# if __name__ == '__main__':
# 	app.run(debug=True)


from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
import os


app = Flask(__name__)

# Load your saved models
scaler = pickle.load(open('scaler.pkl', 'rb'))
lr = pickle.load(open('lr.pkl', 'rb'))

# ------------------------
# ROUTES
# ------------------------

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/prediction')
def prediction():
    return render_template('prediction.html')

@app.route('/data-info')
def data_info():
    df = pd.read_csv('static/data/Diabetes-dataset.csv')

    # Select exactly 9 columns (in order)
    selected_columns = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
    ]
    
    df = df[selected_columns]
    data = df.to_dict(orient='records')
    
    return render_template('data-info.html', columns=selected_columns, data=data)
@app.route('/visualization')
def visualization():
    plot_dir = os.path.join(app.static_folder, 'assets', 'plots')
    plots = []
    
    # Loop through all .png images in the folder
    for file in os.listdir(plot_dir):
        if file.endswith('.png'):
            plots.append({
                "name": os.path.splitext(file)[0].replace("_", " ").title(),  # for heading
                "path": f"assets/plots/{file}"
            })
    
    return render_template('visualization.html', plots=plots)

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/faq')
def faq():
    return render_template('faq.html')

# ------------------------
# PREDICTION RESULT ROUTE
# ------------------------

@app.route('/result', methods=['POST'])
def result():
    try:
        # Collect form inputs
        Age = int(request.form.get("Age"))
        Glucose = int(request.form.get("Glucose"))
        BloodPressure = int(request.form.get("BloodPressure"))
        Insulin = int(request.form.get("Insulin"))
        BMI = float(request.form.get("BMI"))
        SkinThickness = int(request.form.get("SkinThickness"))
        DiabetesPedigreeFunction = float(request.form.get("DiabetesPedigreeFunction"))

        # Combine into array
        input_data = np.array([[Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]])

        # Scale and predict
        scaled_data = scaler.transform(input_data)
        prediction = lr.predict(scaled_data)[0]

        # Interpret the prediction
        if prediction == 0:
            result_text = "The result does not indicate Diabetes."
        else:
            result_text = "The result indicates Diabetes."

        # Render result page
        return render_template('result.html', prediction=result_text)

    except Exception as e:
        return render_template('result.html', prediction=f"Error: {str(e)}")

# ------------------------
# RUN FLASK APP
# ------------------------
if __name__ == '__main__':
    app.run(debug=True)

