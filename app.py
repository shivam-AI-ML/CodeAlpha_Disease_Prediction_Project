from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
cancer_model = joblib.load("models/cancer_model_small.pkl")
heart_model = joblib.load("models/heart_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/diabetes")
def diabetes():
    return render_template("diabetes.html")


@app.route("/heart")
def heart():
    return render_template("heart.html")


@app.route("/cancer")
def cancer():
    return render_template("cancer.html")


@app.route("/predict_heart", methods=["POST"])
def predict_heart():

    values = [
        float(request.form["age"]),
        float(request.form["sex"]),
        float(request.form["cp"]),
        float(request.form["trestbps"]),
        float(request.form["chol"]),
        float(request.form["fbs"]),
        float(request.form["restecg"]),
        float(request.form["thalach"]),
        float(request.form["exang"]),
        float(request.form["oldpeak"]),
        float(request.form["slope"]),
        float(request.form["ca"]),
        float(request.form["thal"])
    ]

    data = np.array([values])

    prediction = heart_model.predict(data)

    if prediction[0] == 1:
        result = "Heart Disease Detected"
    else:
        result = "No Heart Disease"

    return render_template("heart.html", prediction_text=result)
@app.route("/predict_cancer", methods=["POST"])
def predict_cancer():

    values = [
        float(request.form["r"]),
        float(request.form["t"]),
        float(request.form["p"]),
        float(request.form["a"]),
        float(request.form["s"])
    ]

    data = np.array([values])

    prediction = cancer_model.predict(data)

    if prediction[0] == 1:
        result = "Cancer Detected"
    else:
        result = "No Cancer"

    return render_template("cancer.html", prediction_text=result)
if __name__ == "__main__":
    app.run(debug=True)