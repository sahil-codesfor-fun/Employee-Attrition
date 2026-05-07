# Predicting Employee Attrition: A Data-Driven Approach

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)

An end-to-end Machine Learning project that predicts employee attrition using Logistic Regression and Discriminant Analysis models, presented via a highly professional, dark-themed glassmorphism Streamlit dashboard.

## 🚀 Features

- **Executive Dashboard:** High-level KPIs and interactive Plotly visualizations.
- **Exploratory Data Analysis:** Real-time correlation heatmaps, variance inflation factor (VIF) checks, and distribution analyses.
- **Advanced Machine Learning:** Compares Logistic Regression, Linear Discriminant Analysis (LDA), and Quadratic Discriminant Analysis (QDA).
- **Interactive Predictions:** Predict individual employee attrition risks with a beautiful form UI or batch process via CSV upload.
- **PDF Report Generation:** Export detailed prediction reports and HR recommendations to PDF.
- **HR Insights:** Explains feature importance and provides actionable retention strategies.

## 📁 Project Structure

```
employee_attrition/
│
├── app.py                     # Main application entry point
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
│
├── data/                      # Dataset storage (auto-downloaded)
├── models/                    # Serialized machine learning models (.pkl)
│
├── pages/                     # Streamlit multi-page structure
│   ├── 1_dashboard.py
│   ├── 2_data_analysis.py
│   ├── 3_model_training.py
│   ├── 4_prediction.py
│   ├── 5_model_comparison.py
│   └── 6_hr_insights.py
│
├── utils/                     # Modular helper functions
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── modeling.py
│   └── ui_components.py
│
└── assets/                    # Static assets
    └── style.css              # Custom dark glassmorphism styling
```

## 🛠️ Installation & Setup

1. **Clone the repository** (if applicable) or navigate to the project directory:
   ```bash
   cd employee-attrition
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

*Note: The application will automatically download the IBM HR Analytics dataset upon first run.*

## 🧠 Machine Learning Details

- **Preprocessing:** Categorical variables are One-Hot Encoded. Numerical features are scaled using `StandardScaler`. Missing values and non-informative features are dropped.
- **Models Used:** 
  - `LogisticRegression` (with balanced class weights)
  - `LinearDiscriminantAnalysis`
  - `QuadraticDiscriminantAnalysis`
- **Evaluation:** Models are evaluated using Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Calibration Curves.

## 🎨 UI/UX Design

The application features a custom, futuristic UI built with Streamlit and CSS:
- **Glassmorphism Cards:** Semi-transparent background with blur effects.
- **Dark Mode Palette:** Indigo, Purple, Cyan, Emerald, and Slate colors.
- **Animations:** Smooth fade-in effects for data loading and section rendering.
