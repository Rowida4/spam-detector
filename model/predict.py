from pathlib import Path

import joblib

from model.preprocess import clean_text  # needed so joblib can unpickle the pipeline

MODEL_PATH = Path(__file__).parent / "spam_model.pkl"
_model = None


def load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def inference(text: str) -> dict:
    """Return label ('spam'/'ham') and spam probability for one message."""
    model = load_model()
    proba = model.predict_proba([clean_text(text)])[0]
    spam_prob = float(proba[list(model.classes_).index("spam")])
    label = "spam" if spam_prob >= 0.5 else "ham"
    return {
        "label": label,
        "spam_probability": spam_prob,
        "confidence": spam_prob if label == "spam" else 1 - spam_prob,
    }


def top_spam_words(text: str, n: int = 5):
    """Words in the message that push the prediction toward spam (explanation)."""
    model = load_model()
    vec, nb = model.named_steps["tfidf"], model.named_steps["nb"]
    idx = list(nb.classes_).index("spam")
    ham = 1 - idx
    log_ratio = nb.feature_log_prob_[idx] - nb.feature_log_prob_[ham]
    vocab = vec.vocabulary_
    tokens = set(vec.build_analyzer()(clean_text(text)))
    scored = [(t, float(log_ratio[vocab[t]])) for t in tokens if t in vocab]
    return sorted(scored, key=lambda x: x[1], reverse=True)[:n]
