# 📧 Spam Message Detector

A machine-learning app that classifies a text message (SMS/email) as **spam** or **ham** using **TF-IDF + Multinomial Naive Bayes**, with a Streamlit interface that shows the prediction, confidence, and the words that triggered the spam score.


## Results (test set)
| Class | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| ham   | 0.989 | 0.996 | 0.992 |
| spam  | 0.968 | 0.924 | 0.945 |

Overall accuracy: **98.65%**

## Dataset
[SMS Spam Collection (UCI)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) — 5,572 labelled messages (copy in `data/sms.tsv`).

## Project structure
```
app.py                  # Streamlit UI
model/preprocess.py     # text cleaning
model/predict.py        # inference(text)
model/spam_model.pkl    # exported pipeline (TF-IDF + NB)
spam_detection.ipynb    # EDA, preprocessing, training, evaluation, export
data/sms.tsv
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Contributions
See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
