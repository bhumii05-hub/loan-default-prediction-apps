from pathlib import Path
import pickle
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.preprocess import load_data
    from src.utils import (
        compute_metrics,
        ensure_dir,
        save_classification_report,
        save_confusion_matrix,
        save_json,
        save_pr_curve,
        save_roc_curve,
        save_top_feature_importance,
    )
except ModuleNotFoundError:
    from preprocess import load_data
    from utils import (
        compute_metrics,
        ensure_dir,
        save_classification_report,
        save_confusion_matrix,
        save_json,
        save_pr_curve,
        save_roc_curve,
        save_top_feature_importance,
    )


def train_and_save_model() -> Path:
    X_train, X_test, y_train, y_test = load_data()

    numeric_features = X_train.select_dtypes(exclude="object").columns.tolist()
    categorical_features = X_train.select_dtypes(include="object").columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=150, random_state=42)),
        ]
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_prob)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, scoring="roc_auc", cv=cv, n_jobs=-1)
    metrics["cv_roc_auc_mean"] = float(np.mean(cv_scores))
    metrics["cv_roc_auc_std"] = float(np.std(cv_scores))

    print("Evaluation Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    model_dir = Path(__file__).resolve().parents[1] / "model"
    ensure_dir(model_dir)
    reports_dir = ensure_dir(model_dir / "reports")
    plots_dir = ensure_dir(model_dir / "plots")

    model_path = model_dir / "model.pkl"
    with model_path.open("wb") as f:
        pickle.dump(model, f)

    save_json(metrics, reports_dir / "metrics.json")
    save_classification_report(y_test, y_pred, reports_dir / "classification_report.txt")
    save_confusion_matrix(y_test, y_pred, plots_dir / "confusion_matrix.png")
    save_roc_curve(y_test, y_prob, plots_dir / "roc_curve.png")
    save_pr_curve(y_test, y_prob, plots_dir / "precision_recall_curve.png")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out().tolist()
    save_top_feature_importance(
        feature_names,
        classifier.feature_importances_,
        plots_dir / "feature_importance.png",
    )

    print(f"Saved model to: {model_path}")
    print(f"Saved reports to: {reports_dir}")
    print(f"Saved plots to: {plots_dir}")
    return model_path


if __name__ == "__main__":
    train_and_save_model()
