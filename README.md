# 🧠 Predict Employee Attrition Using Machine Learning

A complete, end-to-end machine learning project that predicts whether an employee
is likely to leave an organization, using HR data and four ML algorithms.

---

## 📁 Project Structure

```
employee_attrition/
├── data/                         # Dataset (auto-generated)
│   └── HR_Employee_Attrition.csv
├── models/                       # Saved trained models (.pkl)
├── plots/                        # All EDA & evaluation charts (.png)
├── reports/                      # Model comparison CSV
├── templates/
│   └── index.html                # Flask web dashboard
│
├── generate_dataset.py           # Generates synthetic IBM HR dataset
├── data_preprocessing.py         # Cleaning, encoding, scaling, splitting
├── eda.py                        # 10 EDA visualizations
├── model_training.py             # Trains LR, DT, RF, SVM
├── model_evaluation.py           # Metrics, confusion matrix, ROC, importance
├── predict.py                    # CLI prediction for a sample employee
├── run_all.py                    # ★ Master pipeline runner
├── app.py                        # Flask web dashboard
└── requirements.txt
```

---

## ⚡ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Full Pipeline (Recommended)
```bash
python run_all.py
```
This will:
- Generate the HR dataset (1,470 records)
- Run EDA and save 10 plots to `plots/`
- Train 4 ML models and save to `models/`
- Evaluate models and save report to `reports/`
- Run a sample prediction

### 3. Launch Web Dashboard
```bash
python app.py
```
Then open: **http://localhost:5000**

---

## 🛠️ Run Individual Modules

| Script | Purpose |
|---|---|
| `python generate_dataset.py` | Generate HR dataset |
| `python eda.py` | Exploratory Data Analysis |
| `python model_training.py` | Train all models |
| `python model_evaluation.py` | Evaluate & compare models |
| `python predict.py --model random_forest` | CLI prediction |

---

## 🤖 Machine Learning Models

| Model | Class Weight | Notes |
|---|---|---|
| Logistic Regression | Balanced | Linear baseline |
| Decision Tree | Balanced | Depth-limited (max_depth=6) |
| Random Forest | Balanced | 200 estimators |
| Support Vector Machine | Balanced | RBF kernel |

---

## 📊 Performance Metrics

- **Accuracy** – Overall correct predictions
- **Precision** – True positives among predicted positives
- **Recall** – True positives among actual positives
- **F1-Score** – Harmonic mean of precision & recall
- **ROC-AUC** – Area under the ROC curve
- **Confusion Matrix** – Per-class prediction breakdown

---

## 🗃️ Dataset Features

| Category | Features |
|---|---|
| Demographic | Age, Gender, MaritalStatus, Education, DistanceFromHome |
| Job | Department, JobRole, JobLevel, BusinessTravel, OverTime |
| Compensation | MonthlyIncome, DailyRate, HourlyRate, StockOptionLevel, PercentSalaryHike |
| Satisfaction | JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance, JobInvolvement |
| Experience | TotalWorkingYears, YearsAtCompany, YearsInCurrentRole, NumCompaniesWorked |
| **Target** | **Attrition (Yes / No)** |

---

## 📦 Libraries Used

- **NumPy & Pandas** – Data manipulation
- **Matplotlib & Seaborn** – Visualization
- **Scikit-learn** – ML models & evaluation
- **Flask** – Web dashboard
- **Joblib** – Model persistence

---

## 👤 Author

**Academic Project Submission** – Predict Employee Attrition Based on HR Data
