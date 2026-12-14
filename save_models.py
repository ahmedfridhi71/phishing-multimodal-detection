"""Réentraîne les modèles URL / HTML depuis data/processed/ et les sauvegarde dans models/.

Les hyperparamètres sont ceux retenus dans src/step_test_final.py :
  - Mod 1  (URL)          : TF-IDF char 2-5 + LogisticRegression C=10
  - Mod 2A (HTML texte)   : TF-IDF mots 1-2 + LinearSVC calibré
  - Mod 2B (HTML struct.) : 6 compteurs log1p + GradientBoosting
  - Fusion                : LogisticRegression sur [p_url, p_html_texte, p_html_structure, p_image]

La fusion est entraînée sur les probabilités du split VAL (stacking propre : les experts
n'ont pas vu ces sites), avec les probas image déjà calculées dans
data/processed/mod3_image_val_probs.parquet. Le modèle image (mod3_resnet50.pt) n'est
pas réentraîné : le backend le charge directement depuis data/processed/.

Usage :  python save_models.py
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.svm import LinearSVC

PROJECT = Path(__file__).resolve().parent
PROCESSED = PROJECT / "data" / "processed"
MODELS = PROJECT / "models"
MODELS.mkdir(exist_ok=True)
SEED = 42
STRUCT_COLS = ["n_forms", "n_password", "n_inputs", "n_links", "n_scripts", "n_iframes"]


def score(nom, y, p):
    f1 = f1_score(y, (p >= 0.5).astype(int))
    auc = roc_auc_score(y, p)
    print(f"  {nom:<28} F1={f1:.3f}  AUC={auc:.3f}")
    return {"F1": round(float(f1), 3), "AUC": round(float(auc), 3)}


t0 = time.time()
df = pd.read_parquet(PROCESSED / "phish360_ready.parquet")
html = pd.read_parquet(PROCESSED / "phish360_html_text.parquet")
df = df.merge(html, on="folder_name", how="left")
df["doc"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
train = df[df["split"] == "train"].reset_index(drop=True)
val = df[df["split"] == "val"].reset_index(drop=True)
print(f"train: {len(train)} | val: {len(val)}")
metrics = {}

# --- Mod 1 : URL ---------------------------------------------------------
print("\n[Mod 1] URL ...")
vec1 = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                       sublinear_tf=True, max_features=300000)
clf1 = LogisticRegression(max_iter=1000, solver="liblinear", C=10.0, random_state=SEED)
clf1.fit(vec1.fit_transform(train["url"]), train["label"])
p_url = clf1.predict_proba(vec1.transform(val["url"]))[:, 1]
metrics["mod1_url_val"] = score("val", val["label"], p_url)
joblib.dump({"vectorizer": vec1, "clf": clf1}, MODELS / "mod1_url.joblib", compress=3)

# --- Mod 2A : HTML texte -------------------------------------------------
print("\n[Mod 2A] HTML texte ...")
vec2 = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_df=0.9,
                       sublinear_tf=True, max_features=200000, strip_accents="unicode")
clf2 = CalibratedClassifierCV(LinearSVC(max_iter=2000, C=1.0, random_state=SEED))
clf2.fit(vec2.fit_transform(train["doc"]), train["label"])
p_txt = clf2.predict_proba(vec2.transform(val["doc"]))[:, 1]
metrics["mod2a_html_val"] = score("val", val["label"], p_txt)
joblib.dump({"vectorizer": vec2, "clf": clf2}, MODELS / "mod2a_html_text.joblib", compress=3)

# --- Mod 2B : HTML structure ---------------------------------------------
print("\n[Mod 2B] HTML structure ...")
clf2b = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=SEED)
clf2b.fit(np.log1p(train[STRUCT_COLS].fillna(0)).values, train["label"])
p_str = clf2b.predict_proba(np.log1p(val[STRUCT_COLS].fillna(0)).values)[:, 1]
metrics["mod2b_struct_val"] = score("val", val["label"], p_str)
joblib.dump({"clf": clf2b, "columns": STRUCT_COLS}, MODELS / "mod2b_html_struct.joblib", compress=3)

# --- Fusion (stacking sur VAL) -------------------------------------------
print("\n[Fusion] LogReg sur les probas VAL ...")
img = pd.read_parquet(PROCESSED / "mod3_image_val_probs.parquet")
probs = val[["folder_name", "label"]].assign(p_url=p_url, p_html_texte=p_txt, p_html_structure=p_str)
probs = probs.merge(img, on="folder_name", how="inner")
assert len(probs) == len(val), "probas image manquantes pour certains sites VAL"
features = ["p_url", "p_html_texte", "p_html_structure", "p_image"]
X, y = probs[features].values, probs["label"].values
metrics["mod3_image_val"] = score("image (parquet)", y, probs["p_image"].values)
clf_f = LogisticRegression(max_iter=1000, random_state=SEED)
p_cv = cross_val_predict(clf_f, X, y, cv=5, method="predict_proba")[:, 1]
metrics["fusion_val_cv5"] = score("fusion (CV 5 plis)", y, p_cv)
metrics["fusion_moyenne_val"] = score("moyenne simple", y, X.mean(axis=1))
clf_f.fit(X, y)
joblib.dump({"clf": clf_f, "features": features}, MODELS / "fusion.joblib", compress=3)
print("  poids :", dict(zip(features, np.round(clf_f.coef_[0], 3).tolist())))

meta = {
    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    "sklearn_version": sklearn.__version__,
    "image_model": str((PROCESSED / "mod3_resnet50.pt").relative_to(PROJECT)),
    "fusion_features": features,
    "threshold": 0.5,
    "metrics": metrics,
}
(MODELS / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(f"\nModèles sauvegardés dans {MODELS} ({time.time() - t0:.0f} s)")
for f in sorted(MODELS.iterdir()):
    print(f"  {f.name:<26} {f.stat().st_size / 1e6:7.1f} Mo")
