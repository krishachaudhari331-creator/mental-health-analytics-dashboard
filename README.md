# Mental Health Analytics Dashboard

An interactive web-based dashboard built using Python, Flask, and Machine Learning to analyze mental health survey data, visualize wellbeing patterns, compare machine-learning models, and predict mental health risk categories.

## About the Project

The Mental Health Analytics Dashboard explores mental health survey data through interactive visualizations and machine-learning techniques.

It helps users understand patterns related to stress, anxiety, demographics, work hours, and mental health risk factors through an easy-to-use web interface.

## Key Features

- **Overview:** Displays key statistics and mental health indicators.
- **Demographics:** Explores respondent demographics and patterns.
- **Risk Factors:** Analyzes factors associated with mental health risk.
- **Trends:** Visualizes patterns and trends in the survey data.
- **Predict:** Provides a mental health risk prediction interface.
- **Models:** Compares machine-learning models and their performance.
- **Model Evaluation:** Includes confusion matrices, accuracy comparisons, and ROC curves.

## Dashboard Preview

The dashboard provides an interactive view of mental health statistics, including stress and anxiety scores, high-risk cohort percentage, work hours, and demographic patterns.

<!-- Upload your screenshots into a folder named screenshots, then add their image links here. -->

![Dashboard Overview](screenshots/overview.png)

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Joblib
- HTML
- CSS
- JavaScript

## Machine Learning Models

The project includes multiple machine-learning algorithms for comparison, including:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors (KNN)

Saved models are stored in `all_models.joblib`.

## Project Structure

```text
mental-health-analytics-dashboard/
│
├── static/
├── templates/
├── app.py
├── train_models.py
├── regenerate_plots.py
├── all_models.joblib
├── project4.csv
├── confusion_matrices.png
├── model_accuracy_comparison.png
├── roc_curves.png
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/krishachaudhari331-creator/mental-health-analytics-dashboard.git
```

### 2. Navigate to the project folder

```bash
cd mental-health-analytics-dashboard
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment (Windows PowerShell)

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Application

Start the Flask application:

```bash
python app.py
```

After the server starts, open your browser and visit:

**http://127.0.0.1:5000/dashboard**

**Note:** This is a local development URL. The Flask application must be running on your computer for the dashboard to open. To make it accessible to other users online, the application needs to be deployed.

## Dataset

The project uses `project4.csv` as its survey dataset.

The dataset is used to explore respondent demographics, stress and anxiety scores, work-related patterns, and other mental health indicators.

## Model Evaluation

The project includes visual evaluation outputs such as:

- Confusion matrices
- Model accuracy comparison
- ROC curves

These visualizations help compare the performance of the implemented machine-learning models.

## Disclaimer

This project is developed for educational and analytical purposes only. Its predictions are not a medical diagnosis and should not replace professional mental health assessment or advice.

## Author

**Krisha Chaudhari**

GitHub: [@krishachaudhari331-creator](https://github.com/krishachaudhari331-creator)
