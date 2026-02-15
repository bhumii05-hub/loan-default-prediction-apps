# Loan Default Prediction

This project trains a binary classifier to predict whether a loan will be fully paid (`not.fully.paid`).

## Run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Train and evaluate:
```bash
python src/train_model.py
```

3. Launch app:
```bash
streamlit run app.py
```

## Outputs

After training, artifacts are generated under `model/`:

- `model/model.pkl` - trained sklearn pipeline
- `model/reports/metrics.json` - test-set metrics + cross-validation ROC-AUC summary
- `model/reports/classification_report.txt` - precision/recall/F1 per class
- `model/plots/confusion_matrix.png`
- `model/plots/roc_curve.png`
- `model/plots/precision_recall_curve.png`
- `model/plots/feature_importance.png`

## Streamlit Cloud Deployment

1. Train locally and generate model artifacts:
```bash
python src/train_model.py
```

2. Ensure these files are committed to your repo:
- `app.py`
- `requirements.txt`
- `runtime.txt`
- `.streamlit/config.toml`
- `model/model.pkl`

3. On Streamlit Cloud, create a new app with:
- Main file path: `app.py`
- Python version: from `runtime.txt` (`3.11.9`)

4. Deploy. The app validates that `model/model.pkl` exists at startup and shows a clear error if missing.
