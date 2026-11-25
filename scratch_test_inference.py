import joblib
from src.preprocessing import clean_text_statement

sample_text = "Breaking: Armed police surround Sydney cafe as hostages held inside by gunman."
cleaned = clean_text_statement(sample_text)

for exp in ["r0", "r1", "r2", "r3"]:
    p = f"results/models/{exp}_tfidf_logreg.joblib"
    pipe = joblib.load(p)
    pred = pipe.predict([cleaned])[0]
    probs = pipe.predict_proba([cleaned])[0]
    classes = pipe.classes_
    fake_prob = probs[list(classes).index(1)]
    real_prob = probs[list(classes).index(0)]
    print(f"[{exp.upper()}] Pred: {pred} (0=Real, 1=Fake) | Real Prob: {real_prob:.4f} | Fake Prob: {fake_prob:.4f}")
