# Copyright 2026 Sunil Valiyachalla
# SPDX-License-Identifier: Apache-2.0
"""Sponsor-a-Paw: train the wait-time model and export it for the browser.

Data: PetFinder.my Adoption Prediction (Kaggle), train/train.csv. The target,
AdoptionSpeed, is how soon a listed pet was adopted:
  0 same day, 1 within 1-7 days, 2 within 8-30 days, 3 within 31-90 days,
  4 not adopted after 100 days.

The model only uses fields a rescuer types into a listing form (plus how many
pets that rescuer lists), so the website can score a brand-new pet in the
browser. Validation groups folds by RescuerID so no rescuer is in both train
and validation (rescuer style leaks otherwise).

Outputs (only model parameters and aggregate statistics, never data rows):
  docs/model/model.json   trees, feature list, class mapping, priors
  ml/report.json          validation metrics, baselines, calibration, errors

Usage: python ml/train.py --data /path/to/train.csv [--out docs/model] [--oof oof.npy] [--booster model.txt]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

import lightgbm as lgb

CLASSES = [0, 1, 2, 3, 4]
# Days each AdoptionSpeed class stands for, used for the expected wait. Class 4
# is open-ended ("not adopted after 100 days"); 120 days is our stated
# assumption and the site shows it as such.
CLASS_DAYS = [0.5, 4.0, 19.0, 60.0, 120.0]
MIXED_BREED = 307
FEATURES = [
    "Type", "Age", "Breed1", "is_mixed", "breed_freq", "Gender", "Color1", "Color2", "MaturitySize",
    "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt",
    "PhotoAmt", "has_name", "desc_words", "rescuer_count",
]
PARAMS = dict(
    objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=15, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=2,
)


def features(df: pd.DataFrame, breed_freq: dict[int, float] | None = None) -> tuple[pd.DataFrame, dict[int, float]]:
  """Builds the model inputs from listing fields; returns them and the breed frequencies used."""
  out = pd.DataFrame(index=df.index)
  for c in ["Type", "Age", "Breed1", "Gender", "Color1", "Color2", "MaturitySize", "FurLength", "Vaccinated",
            "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"]:
    out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
  b1, b2 = out["Breed1"], pd.to_numeric(df["Breed2"], errors="coerce").fillna(0)
  out["is_mixed"] = ((b1 == MIXED_BREED) | ((b2 != 0) & (b2 != b1))).astype(int)
  if breed_freq is None:
    counts = b1.value_counts()
    breed_freq = {int(k): float(v) / len(b1) for k, v in counts.items()}
  out["breed_freq"] = b1.map(lambda b: breed_freq.get(int(b), 0.0))
  names = df["Name"].fillna("").astype(str).str.strip()
  out["has_name"] = ((names != "") & ~names.str.lower().str.contains("no name|unknown|^nil$")).astype(int)
  out["desc_words"] = df["Description"].fillna("").astype(str).str.split().str.len()
  out["rescuer_count"] = df.groupby("RescuerID")["RescuerID"].transform("count")
  return out[FEATURES], breed_freq


def expected_days(proba: np.ndarray) -> np.ndarray:
  return proba @ np.array(CLASS_DAYS)


def qwk(y, pred) -> float:
  return float(cohen_kappa_score(y, pred, weights="quadratic"))


def best_thresholds(score: np.ndarray, y: np.ndarray) -> list[float]:
  """Cut points on the expected class that maximize QWK (coordinate search)."""
  cuts = [0.5, 1.5, 2.5, 3.5]
  for _ in range(3):
    for i in range(4):
      lo = cuts[i - 1] + 0.01 if i else 0.0
      hi = cuts[i + 1] - 0.01 if i < 3 else 4.0
      grid = np.linspace(lo, hi, 60)
      vals = [qwk(y, np.digitize(score, cuts[:i] + [g] + cuts[i + 1:])) for g in grid]
      cuts[i] = float(grid[int(np.argmax(vals))])
  return cuts


def compact_tree(node: dict) -> list | float:
  """[feature, threshold, default_left, missing, left, right] or a leaf value."""
  if "leaf_value" in node:
    return round(float(node["leaf_value"]), 6)
  if node.get("decision_type", "<=") != "<=":
    raise ValueError("only numerical splits are exported")
  missing = {"None": 0, "Zero": 1, "NaN": 2}[node.get("missing_type", "None")]
  return [node["split_feature"], round(float(node["threshold"]), 6), int(bool(node.get("default_left", True))),
          missing, compact_tree(node["left_child"]), compact_tree(node["right_child"])]


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--data", required=True, help="train.csv of PetFinder.my Adoption Prediction")
  parser.add_argument("--out", default="docs/model")
  parser.add_argument("--report", default="ml/report.json")
  parser.add_argument("--folds", type=int, default=5)
  parser.add_argument("--oof", help="also save out-of-fold probabilities here (.npy, one row per listing; keep it "
                                    "out of the repo)")
  parser.add_argument("--booster", help="also save the final LightGBM model here (text format)")
  args = parser.parse_args()

  df = pd.read_csv(args.data)
  y = df["AdoptionSpeed"].astype(int).to_numpy()
  groups = df["RescuerID"].astype(str).to_numpy()
  X, breed_freq = features(df)

  oof = np.zeros((len(df), 5))
  prior_oof = np.zeros((len(df), 5))
  iters = []
  for fold, (tr, va) in enumerate(GroupKFold(n_splits=args.folds).split(X, y, groups)):
    # breed frequencies from the training part only
    Xtr, bf = features(df.iloc[tr])
    Xva, _ = features(df.iloc[va], bf)
    model = lgb.LGBMClassifier(n_estimators=3000, **PARAMS)
    model.fit(Xtr, y[tr], eval_X=Xva, eval_y=y[va], callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[va] = model.predict_proba(Xva)
    iters.append(model.best_iteration_)
    prior = np.bincount(y[tr], minlength=5) / len(tr)
    prior_oof[va] = prior
    print(f"fold {fold}: best iteration {model.best_iteration_}, log loss {log_loss(y[va], oof[va], labels=CLASSES):.4f}")

  score = oof @ np.arange(5)
  cuts = best_thresholds(score, y)
  pred = np.digitize(score, cuts)
  long_stay = (y == 4).astype(int)
  days_true = np.array(CLASS_DAYS)[y]
  days_pred = expected_days(oof)
  # calibration of P(long stay): predicted vs observed by decile
  p4 = oof[:, 4]
  bins = pd.qcut(p4, 10, labels=False, duplicates="drop")
  calibration = [
      {"decile": int(b), "predicted": round(float(p4[bins == b].mean()), 4), "observed": round(float(long_stay[bins == b].mean()), 4),
       "n": int((bins == b).sum())}
      for b in sorted(set(bins))
  ]
  # simple baselines: class prior; age + photos only
  simple_cols = ["Age", "PhotoAmt"]
  simple_oof = np.zeros((len(df), 5))
  for tr, va in GroupKFold(n_splits=args.folds).split(X, y, groups):
    m = lgb.LGBMClassifier(n_estimators=200, **PARAMS)
    m.fit(X.iloc[tr][simple_cols], y[tr])
    simple_oof[va] = m.predict_proba(X.iloc[va][simple_cols])
  by_type = {}
  for t, name in ((1, "dog"), (2, "cat")):
    mask = X["Type"].to_numpy() == t
    by_type[name] = {"n": int(mask.sum()), "qwk": round(qwk(y[mask], pred[mask]), 4),
                     "long_stay_auc": round(float(roc_auc_score(long_stay[mask], p4[mask])), 4)}
  confusion = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred")).to_dict()
  report = {
      "rows": int(len(df)),
      "validation": f"{args.folds}-fold GroupKFold by RescuerID (out-of-fold)",
      "model": {
          "qwk": round(qwk(y, pred), 4),
          "log_loss": round(float(log_loss(y, oof, labels=CLASSES)), 4),
          "long_stay_auc": round(float(roc_auc_score(long_stay, p4)), 4),
          "days_mae": round(float(np.mean(np.abs(days_true - days_pred))), 2),
          "days_spearman": round(float(pd.Series(days_pred).corr(pd.Series(days_true), method="spearman")), 4),
      },
      "baseline_prior": {
          "log_loss": round(float(log_loss(y, prior_oof, labels=CLASSES)), 4),
          "days_mae": round(float(np.mean(np.abs(days_true - expected_days(prior_oof)))), 2),
      },
      "baseline_age_photos": {
          "qwk": round(qwk(y, np.digitize(simple_oof @ np.arange(5), cuts)), 4),
          "log_loss": round(float(log_loss(y, simple_oof, labels=CLASSES)), 4),
          "long_stay_auc": round(float(roc_auc_score(long_stay, simple_oof[:, 4])), 4),
      },
      "by_type": by_type,
      "calibration_long_stay": calibration,
      "confusion": {str(k): {str(kk): int(vv) for kk, vv in v.items()} for k, v in confusion.items()},
      "thresholds": [round(c, 4) for c in cuts],
      "best_iterations": iters,
  }

  # final model on all rows, with the mean number of rounds
  rounds = int(np.mean(iters))
  final = lgb.LGBMClassifier(n_estimators=rounds, **PARAMS)
  final.fit(X, y)
  dump = final.booster_.dump_model()
  importance = dict(zip(FEATURES, final.booster_.feature_importance("gain").round(1).tolist()))
  report["feature_importance_gain"] = dict(sorted(importance.items(), key=lambda kv: -kv[1]))
  trees = [compact_tree(t["tree_structure"]) for t in dump["tree_info"]]
  model_json = {
      "format": 1,
      "features": FEATURES,
      "num_class": 5,
      "class_days": CLASS_DAYS,
      "class_labels": ["same day", "1-7 days", "8-30 days", "31-90 days", "over 100 days"],
      "mixed_breed": MIXED_BREED,
      "breed_freq": {str(k): round(v, 6) for k, v in breed_freq.items()},
      "trees": trees,
      "metrics": report["model"],
      "trained_rows": int(len(df)),
  }
  if args.oof:
    np.save(args.oof, oof)
  if args.booster:
    final.booster_.save_model(args.booster)
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  (out / "model.json").write_text(json.dumps(model_json, separators=(",", ":")))
  # a few probe rows (synthetic) with Python's answers, for the JS parity test
  rng = np.random.default_rng(7)
  probes = []
  for _ in range(25):
    row = {f: float(rng.choice(X[f].to_numpy())) for f in FEATURES}
    probes.append({"x": row, "proba": [round(float(p), 8) for p in final.predict_proba(pd.DataFrame([row])[FEATURES])[0]]})
  (out / "probes.json").write_text(json.dumps(probes))
  pathlib.Path(args.report).write_text(json.dumps(report, indent=2))
  print(json.dumps(report["model"], indent=2))
  print(f"wrote {out / 'model.json'} ({os.path.getsize(out / 'model.json') // 1024} KB, {len(trees)} trees)")


if __name__ == "__main__":
  main()
