# Disease Prediction System

A Machine Learning based web application that predicts the likelihood of different diseases using patient health parameters. The project uses trained ML models and a Flask web interface for easy interaction.

## Features

- Diabetes Prediction
- Heart Disease Prediction
- Cancer Prediction
- User-friendly Web Interface
- Pre-trained Machine Learning Models
- Separate prediction pages for each disease

---

## Project Structure

```text
DISEASE_PREDICTION_PROJECT/
│
├── data/
│   ├── diabetes.csv
│   └── heart.csv
│
├── models/
│   ├── cancer_model.pkl
│   ├── cancer_model_small.pkl
│   ├── diabetes_model.pkl
│   └── heart_model.pkl
│
├── templates/
│   ├── index.html
│   ├── diabetes.html
│   ├── heart.html
│   └── cancer.html
│
├── app.py
├── train_diabetes.py
├── train_heart.py
├── train_cancer.py
├── train_cancer_small.py
├── check_cancer_features.py
├── check_heart_features.py
├── show_features.py
├── accuracy_chart.py
└── README.md
```

---

## Technologies Used

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- HTML/CSS

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/disease-prediction-project.git
cd disease-prediction-project
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / Mac

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install flask pandas numpy scikit-learn joblib
```

---

## Running the Application

Start the Flask server:

```bash
python app.py
```

You should see:

```text
* Running on http://127.0.0.1:5000
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## Model Training

To retrain the models:

### Diabetes Model

```bash
python train_diabetes.py
```

### Heart Disease Model

```bash
python train_heart.py
```

### Cancer Model

```bash
python train_cancer.py
```

### Small Cancer Model

```bash
python train_cancer_small.py
```

The trained models will be saved in the `models/` directory.

---

## Dataset

The project uses disease-related healthcare datasets stored inside the `data/` folder.

- Diabetes Dataset
- Heart Disease Dataset
- Cancer Dataset

> Ensure datasets are available before retraining the models.

---

## Screenshots

Add screenshots of:

- Home Page
- Diabetes Prediction Page
- Heart Disease Prediction Page
- Cancer Prediction Page
- Prediction Results

Example:

```md
![Home Page](screenshots/home.png)
```

---

## Future Improvements

- User Authentication
- Disease History Tracking
- More Disease Prediction Models
- Model Performance Dashboard
- Deployment on Cloud Platforms

---

## Author

Your Name

GitHub: https://github.com/your-username

---

## License

This project is licensed under the MIT License.
