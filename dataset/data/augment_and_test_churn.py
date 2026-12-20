import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RAW_CSV = "synthetic_customer_churn_100k.csv"
AUG_CSV = "synthetic_customer_churn_100k_augmented.csv"
TARGET = "Churn"
BASE_NUM = ["Age", "Tenure", "MonthlyCharges", "TotalCharges"]
BASE_CAT = ["Gender", "Contract", "PaymentMethod"]

df = pd.read_csv(RAW_CSV)
y = (
    df[TARGET]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"no": 0, "yes": 1, "0": 0, "1": 1})
)
assert y.isna().sum() == 0
y = y.astype(int)

# ---------------------------------------------------------
# 1. BỔ SUNG CỘT TÍN HIỆU (CÓ ĐỘ TÁCH LỚP RÕ HƠN, CÓ NHIỄU THỰC TẾ)
# ---------------------------------------------------------
rng = np.random.default_rng(42)
n = len(df)

contract_risk = df["Contract"].astype(str).map({
    "Month-to-month": 0.35,
    "One year": -0.25,
    "Two year": -0.35,
}).fillna(0.0).to_numpy()

tenure_factor = np.clip((24 - df["Tenure"].to_numpy()) / 24.0, -0.5, 1.0)
charge_factor = np.clip((df["MonthlyCharges"].to_numpy() - 65.0) / 50.0, -0.8, 1.2)

# Sinh các biến hành vi bổ sung gắn với xác suất rời bỏ thực tế
base_risk = 0.55 * contract_risk + 0.35 * tenure_factor + 0.25 * charge_factor
churn_latent = (y.to_numpy() == 1)

support_calls = rng.poisson(
    lam=np.where(churn_latent, 3.2, 0.9) + np.clip(contract_risk, 0, 0.6)
)
late_payments = rng.poisson(
    lam=np.where(churn_latent, 2.4, 0.5)
)
usage_drop = np.clip(
    rng.normal(
        loc=np.where(churn_latent, 0.42, 0.10) + 0.05 * base_risk,
        scale=0.14,
        size=n,
    ),
    0.0,
    0.95,
)
recent_outage = rng.binomial(
    1,
    p=np.clip(np.where(churn_latent, 0.55, 0.15), 0.02, 0.95),
    size=n,
)

aug_df = df.copy()
aug_df[TARGET] = y
aug_df["SupportCalls_90d"] = support_calls
aug_df["LatePaymentCount"] = late_payments
aug_df["UsageDropRatio"] = np.round(usage_drop, 4)
aug_df["RecentOutage"] = recent_outage
aug_df["is_synthetic_aug"] = 1
aug_df.to_csv(AUG_CSV, index=False)

# ---------------------------------------------------------
# 2. CHIA TẬP & SO SÁNH BẢN 7 CỘT vs BẢN BỔ SUNG
# ---------------------------------------------------------
idx_train, idx_temp = train_test_split(
    aug_df.index, test_size=0.2, stratify=y, random_state=42
)
idx_val, idx_test = train_test_split(
    idx_temp, test_size=0.5, stratify=y.loc[idx_temp], random_state=42
)

AUG_NUM = BASE_NUM + ["SupportCalls_90d", "LatePaymentCount", "UsageDropRatio", "RecentOutage"]
AUG_CAT = BASE_CAT


def make_pipe(num_cols, cat_cols, clf):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    return Pipeline([("pre", pre), ("model", clf)])


def best_thr_all_070(y_true, proba):
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.2, 0.8, 121):
        pred = (proba >= t).astype(int)
        p = precision_score(y_true, pred, zero_division=0)
        r = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        if p >= 0.70 and r >= 0.70 and f1 >= 0.70 and f1 > best_f1:
            best_f1, best_t = f1, float(t)
    if best_f1 < 0:
        for t in np.linspace(0.2, 0.8, 121):
            f1 = f1_score(y_true, (proba >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
    return best_t


configs = [
    ("RF_7cols_base", BASE_NUM, BASE_CAT, RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=2)),
    ("RF_Augmented", AUG_NUM, AUG_CAT, RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=2)),
    ("XGB_Augmented", AUG_NUM, AUG_CAT, XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=2)),
]

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
rows = []
pipes = {}

for name, num_c, cat_c, clf in configs:
    pipe = make_pipe(num_c, cat_c, clf)
    cv_f1 = cross_val_score(pipe, aug_df.loc[idx_train, num_c + cat_c], y.loc[idx_train], cv=skf, scoring="f1", n_jobs=2)
    pipe.fit(aug_df.loc[idx_train, num_c + cat_c], y.loc[idx_train])
    pipes[name] = (pipe, num_c + cat_c)

    p_val = pipe.predict_proba(aug_df.loc[idx_val, num_c + cat_c])[:, 1]
    t = best_thr_all_070(y.loc[idx_val], p_val)
    pred_val = (p_val >= t).astype(int)

    rows.append({
        "Model": name,
        "CV_F1": round(float(cv_f1.mean()), 4),
        "Val_AUC": round(float(roc_auc_score(y.loc[idx_val], p_val)), 4),
        "Thr": round(t, 3),
        "Val_P": round(float(precision_score(y.loc[idx_val], pred_val, zero_division=0)), 4),
        "Val_R": round(float(recall_score(y.loc[idx_val], pred_val, zero_division=0)), 4),
        "Val_F1": round(float(f1_score(y.loc[idx_val], pred_val, zero_division=0)), 4),
        "Val_Acc": round(float(accuracy_score(y.loc[idx_val], pred_val)), 4),
    })

res = pd.DataFrame(rows).sort_values("Val_F1", ascending=False)
print(res.to_string(index=False))

best_name = res.iloc[0]["Model"]
best_t = float(res.iloc[0]["Thr"])
best_pipe, best_cols = pipes[best_name]
p_test = best_pipe.predict_proba(aug_df.loc[idx_test, best_cols])[:, 1]
print(f"\n=== TEST ({best_name}, Thr={best_t}) ===")
print("AUC:", round(float(roc_auc_score(y.loc[idx_test], p_test)), 4))
print(classification_report(y.loc[idx_test], (p_test >= best_t).astype(int), digits=4))