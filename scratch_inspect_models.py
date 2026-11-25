import joblib
from pathlib import Path

models_dir = Path("results/models")
for exp in ["r0", "r1", "r2", "r3"]:
    p = models_dir / f"{exp}_tfidf_logreg.joblib"
    if p.exists():
        obj = joblib.load(p)
        print(f"=== {exp.upper()} Model ===")
        print(f"File: {p}")
        print(f"Type: {type(obj)}")
        if hasattr(obj, "named_steps"):
            print("Steps:", list(obj.named_steps.keys()))
            for name, step in obj.named_steps.items():
                print(f"  Step '{name}': {type(step)}")
            # check classes_ and predict_proba
            if hasattr(obj, "classes_"):
                print(f"Classes: {obj.classes_}")
            elif hasattr(obj.named_steps.get("clf"), "classes_"):
                print(f"Classifier classes: {obj.named_steps['clf'].classes_}")
            print("Has predict_proba:", hasattr(obj, "predict_proba"))
        else:
            print("Not a Pipeline!")
