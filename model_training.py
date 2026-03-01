"""
model_training.py
-----------------
Trains four ML classifiers on preprocessed HR data and saves models to disk.
Models: Logistic Regression, Decision Tree, Random Forest, SVM
"""

import numpy as np
import joblib, os, time
from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from data_preprocessing      import load_and_preprocess

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42, class_weight="balanced"),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=6, min_samples_split=10,
        random_state=42, class_weight="balanced"),

    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_split=10,
        random_state=42, class_weight="balanced", n_jobs=-1),

    "Support Vector Machine": SVC(
        kernel="rbf", C=1.0, probability=True,
        random_state=42, class_weight="balanced"),
}


def train_all():
    print("=" * 60)
    print("  MODEL TRAINING")
    print("=" * 60)

    X_train, X_test, y_train, y_test, features = load_and_preprocess()

    trained = {}
    for name, clf in MODELS.items():
        print(f"\n[→] Training : {name}")
        t0 = time.time()
        clf.fit(X_train, y_train)
        elapsed = time.time() - t0

        # Save model
        safe_name = name.lower().replace(" ", "_")
        path = os.path.join(MODEL_DIR, f"{safe_name}.pkl")
        joblib.dump(clf, path)

        train_acc = clf.score(X_train, y_train) * 100
        test_acc  = clf.score(X_test,  y_test)  * 100
        print(f"   Train Accuracy : {train_acc:.2f}%")
        print(f"   Test  Accuracy : {test_acc:.2f}%")
        print(f"   Time           : {elapsed:.2f}s  →  Saved: {path}")
        trained[name] = clf

    # Also save train/test splits for evaluation
    joblib.dump((X_train, X_test, y_train, y_test), os.path.join(MODEL_DIR, "data_splits.pkl"))
    print("\n[✓] Data splits saved to models/data_splits.pkl")
    print("=" * 60)
    return trained


if __name__ == "__main__":
    train_all()
