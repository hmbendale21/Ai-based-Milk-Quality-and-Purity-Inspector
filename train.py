"""Train the two models of Review II and the RF-vs-SVM baseline from the EAI paper."""
import json, sys, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from xgboost import XGBClassifier

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/milk_data.csv"
FEATURES = ["pH", "Temperature", "TDS", "EC", "Turbidity", "Density", "Fat", "SNF"]
df = pd.read_csv(CSV)
print("rows:", len(df), "| missing values:", int(df[FEATURES].isna().sum().sum()))

def metrics(y, p, avg):
    return dict(Accuracy=accuracy_score(y, p), Precision=precision_score(y, p, average=avg, zero_division=0),
                Recall=recall_score(y, p, average=avg, zero_division=0), F1=f1_score(y, p, average=avg, zero_division=0))

# ---------------- Model 1: Quality grade (Low / Medium / High) -------------
le = LabelEncoder().fit(["Low", "Medium", "High"])
X, y = df[FEATURES], le.transform(df["Grade"])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)   # 80/20 as in paper

rf = make_pipeline(MinMaxScaler(), RandomForestClassifier(n_estimators=300, random_state=42))
svm = make_pipeline(MinMaxScaler(), SVC(kernel="rbf", probability=True, random_state=42))
res = {}
for name, m in [("Random Forest", rf), ("SVM (RBF)", svm)]:
    m.fit(Xtr, ytr); res[name] = metrics(yte, m.predict(Xte), "weighted")
cv = cross_val_score(rf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42)).mean()
res["Random Forest"]["CV5_Accuracy"] = cv
joblib.dump({"model": rf, "encoder": le, "features": FEATURES}, "models/quality_model.joblib")

# ---------------- Model 2: Adulteration risk (XGBoost) ----------------------
ya = df["Adulterated"].values
Xtr2, Xte2, ytr2, yte2 = train_test_split(X, ya, test_size=0.20, stratify=ya, random_state=42)
xgb = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.08, subsample=0.9,
                    colsample_bytree=0.9, eval_metric="logloss", random_state=42).fit(Xtr2, ytr2)
res["XGBoost (adulteration)"] = metrics(yte2, xgb.predict(Xte2), "binary")

# adulterant TYPE (extra: which adulterant is most likely)
types = sorted(df["adulterant"].unique())
tl = LabelEncoder().fit(types)
Xt1, Xt2, yt1, yt2 = train_test_split(X, tl.transform(df["adulterant"]), test_size=0.2,
                                      stratify=tl.transform(df["adulterant"]), random_state=42)
xgb_t = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.08, eval_metric="mlogloss",
                      random_state=42).fit(Xt1, yt1)
res["XGBoost (adulterant type)"] = metrics(yt2, xgb_t.predict(Xt2), "weighted")
joblib.dump({"model": xgb, "type_model": xgb_t, "type_encoder": tl, "features": FEATURES},
            "models/adulteration_model.joblib")

# ---------------- Reports ----------------------------------------------------
out = pd.DataFrame(res).T.round(3); print(out); out.to_csv("reports/metrics.csv")
json.dump(res, open("reports/metrics.json", "w"), indent=2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ConfusionMatrixDisplay(confusion_matrix(yte, rf.predict(Xte)), display_labels=le.classes_).plot(ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_title("Quality model (Random Forest)")
ConfusionMatrixDisplay(confusion_matrix(yte2, xgb.predict(Xte2)), display_labels=["Pure", "Adulterated"]).plot(ax=ax[1], cmap="Oranges", colorbar=False)
ax[1].set_title("Adulteration model (XGBoost)")
plt.tight_layout(); plt.savefig("reports/confusion_matrices.png", dpi=150); plt.close()

imp = rf.named_steps["randomforestclassifier"].feature_importances_
o = np.argsort(imp)
plt.figure(figsize=(6, 4)); plt.barh(np.array(FEATURES)[o], imp[o], color="#2a6fb0")
plt.title("Feature importance - quality model"); plt.tight_layout()
plt.savefig("reports/feature_importance.png", dpi=150); plt.close()

plt.figure(figsize=(6, 3.6)); names = ["Random Forest", "SVM (RBF)"]
plt.bar(names, [res[n]["Accuracy"] for n in names], color=["#2a6fb0", "#c9893a"])
plt.ylim(0, 1); plt.ylabel("Accuracy"); plt.title("RF vs SVM (same comparison as EAI paper)")
for i, n in enumerate(names): plt.text(i, res[n]["Accuracy"] + .02, f'{res[n]["Accuracy"]:.2f}', ha="center")
plt.tight_layout(); plt.savefig("reports/rf_vs_svm.png", dpi=150); plt.close()
print("saved models + reports")
