from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from xgboost import XGBClassifier

DATA_DIR = Path("data/processed")
OUT_DIR = Path("results/baseline_models")
RANDOM_STATE = 42

X = np.load(DATA_DIR / "X_morgan3_clean.npy")
y = np.load(DATA_DIR / "y_labels.npy")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

models = {
    "SVC": SVC(probability=True, random_state=RANDOM_STATE),
    "ExtraTrees": ExtraTreesClassifier(random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE),
    "LightGBM": lgb.LGBMClassifier(random_state=RANDOM_STATE, verbose=-1),
}

OUT_DIR.mkdir(parents=True, exist_ok=True)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n=== {name} (ROC-AUC: {auc:.4f}) ===")
    print(classification_report(y_test, y_pred, digits=4))
    joblib.dump(model, OUT_DIR / f"{name.lower()}.joblib")
