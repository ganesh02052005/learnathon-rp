"""
generate_dataset.py
-------------------
Generates a realistic synthetic IBM HR-style employee attrition dataset
and saves it to data/HR_Employee_Attrition.csv
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 1470  # IBM dataset standard size

def generate_dataset():
    departments = ["Sales", "Research & Development", "Human Resources"]
    job_roles = {
        "Sales":                   ["Sales Executive", "Sales Representative", "Manager"],
        "Research & Development":  ["Research Scientist", "Laboratory Technician",
                                    "Healthcare Representative", "Manufacturing Director", "Manager"],
        "Human Resources":         ["Human Resources", "Manager"],
    }
    education_fields = ["Life Sciences", "Medical", "Marketing", "Technical Degree",
                        "Human Resources", "Other"]
    business_travel  = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]

    dept       = np.random.choice(departments, N, p=[0.35, 0.55, 0.10])
    job_role   = [np.random.choice(job_roles[d]) for d in dept]
    educ_field = np.random.choice(education_fields, N, p=[0.41, 0.32, 0.11, 0.09, 0.04, 0.03])
    travel     = np.random.choice(business_travel, N, p=[0.15, 0.71, 0.14])

    age             = np.random.randint(18, 60, N)
    education       = np.random.randint(1, 6, N)
    env_sat         = np.random.randint(1, 5, N)
    gender          = np.random.choice(["Male", "Female"], N, p=[0.60, 0.40])
    hourly_rate     = np.random.randint(30, 101, N)
    job_involve     = np.random.randint(1, 5, N)
    job_level       = np.random.randint(1, 6, N)
    job_sat         = np.random.randint(1, 5, N)
    marital_status  = np.random.choice(["Single", "Married", "Divorced"], N, p=[0.32, 0.46, 0.22])
    monthly_income  = (job_level * 2000 + np.random.randint(500, 5000, N)).clip(1009, 19999)
    monthly_rate    = np.random.randint(2094, 26999, N)
    num_companies   = np.random.randint(0, 10, N)
    over18          = ["Y"] * N
    overtime        = np.random.choice(["Yes", "No"], N, p=[0.28, 0.72])
    pct_hike        = np.random.randint(11, 26, N)
    perf_rating     = np.random.choice([3, 4], N, p=[0.85, 0.15])
    rel_sat         = np.random.randint(1, 5, N)
    std_hours       = [80] * N
    stock_option    = np.random.randint(0, 4, N)
    total_working   = np.random.randint(0, 41, N)
    training_times  = np.random.randint(0, 7, N)
    work_life_bal   = np.random.randint(1, 5, N)
    years_at_co     = np.minimum(np.random.randint(0, 41, N), total_working)
    years_in_role   = np.minimum(np.random.randint(0, 19, N), years_at_co)
    years_last_prom = np.minimum(np.random.randint(0, 16, N), years_at_co)
    years_c_manager = np.minimum(np.random.randint(0, 18, N), years_at_co)
    distance        = np.random.randint(1, 30, N)
    daily_rate      = np.random.randint(102, 1500, N)
    emp_number      = np.arange(1, N + 1)
    emp_count       = [1] * N

    # Attrition logic: weighted probability based on key risk factors
    attrition_prob = (
        0.05
        + 0.15 * (overtime == "Yes")
        + 0.08 * (job_sat <= 2)
        + 0.07 * (env_sat <= 2)
        + 0.06 * (work_life_bal <= 2)
        + 0.05 * (job_involve <= 2)
        + 0.04 * (marital_status == "Single")
        + 0.03 * (travel == "Travel_Frequently")
        + 0.03 * (years_at_co < 3)
        + 0.04 * (monthly_income < 3000)
        - 0.03 * (job_level > 3)
    ).clip(0.02, 0.80)

    attrition_arr = np.array(["Yes" if np.random.rand() < p else "No"
                              for p in attrition_prob])

    df = pd.DataFrame({
        "Age":                        age,
        "Attrition":                  attrition_arr,
        "BusinessTravel":             travel,
        "DailyRate":                  daily_rate,
        "Department":                 dept,
        "DistanceFromHome":           distance,
        "Education":                  education,
        "EducationField":             educ_field,
        "EmployeeCount":              emp_count,
        "EmployeeNumber":             emp_number,
        "EnvironmentSatisfaction":    env_sat,
        "Gender":                     gender,
        "HourlyRate":                 hourly_rate,
        "JobInvolvement":             job_involve,
        "JobLevel":                   job_level,
        "JobRole":                    job_role,
        "JobSatisfaction":            job_sat,
        "MaritalStatus":              marital_status,
        "MonthlyIncome":              monthly_income,
        "MonthlyRate":                monthly_rate,
        "NumCompaniesWorked":         num_companies,
        "Over18":                     over18,
        "OverTime":                   overtime,
        "PercentSalaryHike":          pct_hike,
        "PerformanceRating":          perf_rating,
        "RelationshipSatisfaction":   rel_sat,
        "StandardHours":              std_hours,
        "StockOptionLevel":           stock_option,
        "TotalWorkingYears":          total_working,
        "TrainingTimesLastYear":      training_times,
        "WorkLifeBalance":            work_life_bal,
        "YearsAtCompany":             years_at_co,
        "YearsInCurrentRole":         years_in_role,
        "YearsSinceLastPromotion":    years_last_prom,
        "YearsWithCurrManager":       years_c_manager,
    })

    os.makedirs("data", exist_ok=True)
    out = os.path.join("data", "HR_Employee_Attrition.csv")
    df.to_csv(out, index=False)
    print(f"[✓] Dataset saved → {out}  |  Shape: {df.shape}")
    print(f"    Attrition rate: {(df['Attrition']=='Yes').mean()*100:.1f}%")
    return df

if __name__ == "__main__":
    generate_dataset()
