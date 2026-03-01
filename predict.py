"""
predict.py
----------
Predict attrition risk for a new (or existing) employee.
Usage:
  python predict.py --model random_forest   # pick model name
"""

import numpy as np
import pandas as pd
import joblib, argparse, os

MODEL_MAP = {
    "logistic_regression":    "models/logistic_regression.pkl",
    "decision_tree":          "models/decision_tree.pkl",
    "random_forest":          "models/random_forest.pkl",
    "support_vector_machine": "models/support_vector_machine.pkl",
}

SAMPLE_EMPLOYEE = {
    # Demographic
    "Age":                        35,
    "DistanceFromHome":           10,
    "Education":                   3,   # 1=Below College … 5=Doctor
    "Gender":                      1,   # 0=Female, 1=Male

    # Job
    "Department":                  1,   # 0=HR, 1=R&D, 2=Sales
    "JobLevel":                    2,
    "JobRole":                     3,
    "NumCompaniesWorked":          3,
    "TotalWorkingYears":           8,
    "TrainingTimesLastYear":       3,
    "YearsAtCompany":              5,
    "YearsInCurrentRole":          3,
    "YearsSinceLastPromotion":     1,
    "YearsWithCurrManager":        3,

    # Compensation
    "DailyRate":                 800,
    "HourlyRate":                 65,
    "MonthlyIncome":            5500,
    "MonthlyRate":             15000,
    "PercentSalaryHike":          13,
    "StockOptionLevel":            1,

    # Satisfaction & Balance
    "EnvironmentSatisfaction":     3,   # 1=Low … 4=Very High
    "JobInvolvement":              3,
    "JobSatisfaction":             3,
    "RelationshipSatisfaction":    3,
    "WorkLifeBalance":             3,

    # Other
    "BusinessTravel":              1,   # 0=Non-Travel, 1=Rarely, 2=Frequently
    "EducationField":              0,
    "MaritalStatus":               1,   # 0=Divorced, 1=Married, 2=Single
    "OverTime":                    0,   # 0=No, 1=Yes
    "PerformanceRating":           3,
}


def predict_employee(employee_dict: dict, model_name: str = "random_forest"):
    """Return attrition prediction and probability."""
    model_path = MODEL_MAP.get(model_name)
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError(f"Model '{model_name}' not found at {model_path}.\n"
                                "Run model_training.py first.")

    clf      = joblib.load(model_path)
    scaler   = joblib.load("models/scaler.pkl")
    features = joblib.load("models/feature_names.pkl")

    # Build input array in the correct feature order
    row = np.array([employee_dict.get(f, 0) for f in features], dtype=float)
    row_scaled = scaler.transform(row.reshape(1, -1))

    pred = clf.predict(row_scaled)[0]
    prob = clf.predict_proba(row_scaled)[0] if hasattr(clf, "predict_proba") else None

    return pred, prob, features


def main():
    parser = argparse.ArgumentParser(description="Predict employee attrition")
    parser.add_argument("--model", default="random_forest",
                        choices=list(MODEL_MAP.keys()),
                        help="Model to use for prediction")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  EMPLOYEE ATTRITION PREDICTOR")
    print("=" * 60)
    print(f"  Model : {args.model.replace('_', ' ').title()}")

    pred, prob, features = predict_employee(SAMPLE_EMPLOYEE, args.model)

    print("\n  Employee Profile (Sample):")
    print(f"    Age                    : {SAMPLE_EMPLOYEE['Age']}")
    print(f"    Monthly Income         : ${SAMPLE_EMPLOYEE['MonthlyIncome']:,}")
    print(f"    Job Satisfaction       : {SAMPLE_EMPLOYEE['JobSatisfaction']}/4")
    print(f"    Work-Life Balance      : {SAMPLE_EMPLOYEE['WorkLifeBalance']}/4")
    print(f"    OverTime               : {'Yes' if SAMPLE_EMPLOYEE['OverTime'] else 'No'}")
    print(f"    Years at Company       : {SAMPLE_EMPLOYEE['YearsAtCompany']}")

    print("\n  ─── PREDICTION ─────────────────────────────────")
    if pred == 1:
        risk_level = "🔴 HIGH RISK" if (prob is not None and prob[1] > 0.7) else "🟡 MODERATE RISK"
        print(f"  Result   : {risk_level} – Employee likely to LEAVE")
    else:
        print(f"  Result   : 🟢 LOW RISK – Employee likely to STAY")

    if prob is not None:
        print(f"  Probability of Staying : {prob[0]*100:.1f}%")
        print(f"  Probability of Leaving : {prob[1]*100:.1f}%")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
