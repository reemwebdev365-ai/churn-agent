"""scripts/train_model.py - تدريب موديل الـ churn وحفظه.

التشغيل (من root الـ repo):
    python -m scripts.train_model

القرارات من ملف الخطة:
- 8 features بس (القسم 2).
- Pipeline = OneHotEncoder + StandardScaler + LogisticRegression (القسم 8).
- من غير class_weight عشان الاحتمالات تفضل منطقية مع حدود risk_level.
- الحفظ في models/churn_model.joblib.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# مسارات ثابتة محسوبة من مكان الملف نفسه (مش من المكان اللي بنشغّل منه)
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telco.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = ["Contract", "InternetService", "PaymentMethod",
                        "TechSupport", "OnlineSecurity"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES  # الـ 8 features بالظبط
TARGET = "Churn"


def load_and_clean(path=DATA_PATH):
    """بيقرا الداتا وينضّفها حسب القسم 2."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Telco dataset from Kaggle "
            "and save it as data/telco.csv")
    df = pd.read_csv(path)
    # TotalCharges فيها 11 صف نص فاضي " " (كلهم tenure = 0):
    # coerce بيحوّل أي نص مش رقم لـ NaN، وبعدين نملاها بـ 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df


def build_pipeline():
    """Pipeline واحد: التحويلات + الموديل، فيتحفظوا مع بعض ويتطبقوا بنفس الترتيب."""
    preprocessor = ColumnTransformer(
        transformers=[
            # الأعمدة الرقمية: نوحّد المقياس (متوسط 0 وانحراف 1)
            ("num", StandardScaler(), NUMERIC_FEATURES),
            # الأعمدة النصية: عمود 0/1 لكل قيمة. من غير drop (قرار 3)،
            # وhandle_unknown='ignore' عشان قيمة جديدة ماتكسرش التوقع.
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([
        ("preprocess", preprocessor),
        # من غير class_weight (قرار الخطة). max_iter=1000 عشان التقارب يكمل.
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def main():
    df = load_and_clean()
    X = df[FEATURES]
    y = (df[TARGET] == "Yes").astype(int)  # Yes -> 1 (Churn)، No -> 0

    # 80/20 مع stratify عشان نسبة الـ churn تتحفظ في الجزأين
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = build_pipeline()
    model.fit(X_train, y_train)

    # تقييم بسيط (الدقة مش بتتقيّم في المشروع، بس نطمّن إن الموديل منطقي)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print(f"Rows: {len(df)} | train: {len(X_train)} | test: {len(X_test)}")
    print(f"Accuracy: {accuracy_score(y_test, pred):.3f}")
    print(f"ROC-AUC : {roc_auc_score(y_test, proba):.3f}")
    print(classification_report(y_test, pred, target_names=["No Churn", "Churn"]))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
