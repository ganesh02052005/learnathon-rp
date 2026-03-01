"""
run_all.py
----------
Master script – runs the full pipeline in order:
  1. Generate synthetic dataset
  2. Run EDA (save 10 plots)
  3. Train all four models
  4. Evaluate all models (metrics + charts)
  5. Run sample prediction
"""

import subprocess, sys

def run(script):
    print(f"\n{'='*60}")
    print(f"  RUNNING: {script}")
    print('='*60)
    result = subprocess.run([sys.executable, script], capture_output=False)
    if result.returncode != 0:
        print(f"[ERROR] {script} exited with code {result.returncode}")
        sys.exit(result.returncode)

if __name__ == "__main__":
    print("\n" + "★"*60)
    print("  EMPLOYEE ATTRITION PREDICTION – FULL PIPELINE")
    print("★"*60)

    run("generate_dataset.py")
    run("eda.py")
    run("model_training.py")
    run("model_evaluation.py")
    run("predict.py")

    print("\n" + "★"*60)
    print("  ALL STEPS COMPLETED SUCCESSFULLY!")
    print("  → Dataset  : data/HR_Employee_Attrition.csv")
    print("  → Plots    : plots/")
    print("  → Models   : models/")
    print("  → Reports  : reports/model_comparison.csv")
    print("  → Web App  : python app.py  (then open http://localhost:5000)")
    print("★"*60 + "\n")
