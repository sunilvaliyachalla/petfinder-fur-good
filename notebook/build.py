# Copyright 2026 Sunil Valiyachalla
# SPDX-License-Identifier: Apache-2.0
"""Builds notebook/sponsor-a-paw.ipynb, the Kaggle Notebook that reproduces Sponsor-a-Paw's models.

The notebook runs the repository's own ml/train.py and ml/guard.py at a pinned commit, so its numbers are the
ones the website shows. It prints aggregates only, never data rows.

Usage:
  python notebook/build.py [--commit SHA]                      # write the notebook without outputs
  SPA_REPO=. PF_DATA=/path/train.csv python notebook/build.py --execute   # and run it here
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import tempfile

import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebook" / "sponsor-a-paw.ipynb"

INTRO = """# Sponsor-a-Paw: predicting the wait, funding the wait

Rescue pets that wait longest cost the most to care for. **Sponsor-a-Paw** estimates how long each pet will wait for
adoption and lets sponsors cover those days; rescuers get what-if tips that shorten the wait itself. This notebook
reproduces both models behind the website, end to end:

1. **The wait-time model**: LightGBM on the PetFinder.my Adoption Prediction data, validated with folds grouped by
   rescuer; calibration, ranking value for sponsors, error analysis, and the what-if tips.
2. **The donation guard**: an Isolation Forest that holds unusual sponsorships for review, measured on simulated
   sponsorship logs.

It runs the repository's own `ml/train.py` and `ml/guard.py` at a pinned commit, so the numbers here are the numbers
the site shows. Only aggregates are printed: no listing rows, descriptions or photos.

- Live demo: https://sunilvaliyachalla.github.io/petfinder-fur-good/
- Code: https://github.com/sunilvaliyachalla/petfinder-fur-good (branch `sponsor-a-paw`)
- Needs: the PetFinder.my Adoption Prediction data attached as input, and internet on (to fetch the code and pin
  library versions)."""

SETUP = '''import glob, importlib.metadata as md, json, os, pathlib, subprocess, sys, tempfile

REPO_URL = "https://github.com/sunilvaliyachalla/petfinder-fur-good"
REPO_COMMIT = "{commit}"  # the code this notebook reproduces
ON_KAGGLE = pathlib.Path("/kaggle/working").exists()


def find_repo() -> pathlib.Path:
    for cand in (os.environ.get("SPA_REPO"), ".", ".."):
        if cand and pathlib.Path(cand, "ml", "train.py").exists():
            return pathlib.Path(cand).resolve()
    dst = pathlib.Path(tempfile.gettempdir(), "petfinder-fur-good")  # outside the notebook's output folder
    if not dst.exists():
        subprocess.run(["git", "clone", "--quiet", REPO_URL, str(dst)], check=True)
    subprocess.run(["git", "-C", str(dst), "checkout", "--quiet", REPO_COMMIT], check=True)
    return dst.resolve()


def find_data() -> str:
    if os.environ.get("PF_DATA"):
        return os.environ["PF_DATA"]
    for path in sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True)):
        with open(path, encoding="utf-8", errors="ignore") as f:
            if "AdoptionSpeed" in f.readline():
                return path
    raise FileNotFoundError("Attach the PetFinder.my Adoption Prediction data (train/train.csv) or set PF_DATA.")


def installed(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


REPO, DATA = find_repo(), find_data()
# The repository's scripts run with the library versions the published numbers were made with. They are installed
# into a separate folder used only by those scripts, so this notebook's own kernel keeps the libraries it started with
# (upgrading numpy under a running kernel breaks it).
pins = dict(line.split("==") for line in (REPO / "ml/requirements.txt").read_text().split() if "==" in line)
script_pins = {{k: v for k, v in pins.items() if k != "matplotlib"}}
missing = [f"{{k}}=={{v}}" for k, v in script_pins.items() if installed(k) != v]
SCRIPT_ENV = dict(os.environ)
if missing:
    target = pathlib.Path(tempfile.gettempdir(), "spa-pinned")
    res = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--only-binary=:all:", "--target",
                          str(target), *missing], capture_output=True, text=True)
    if res.returncode == 0:
        SCRIPT_ENV["PYTHONPATH"] = str(target)
        versions = "pinned (" + ", ".join(missing) + ")"
    else:  # no wheels for this Python: run with what is here and say so
        print(res.stderr[-1500:])
        versions = "this environment's (pinned versions unavailable; numbers may differ in the last digits)"
else:
    versions = "pinned (already installed)"
WORK = pathlib.Path("/kaggle/working/out" if ON_KAGGLE else "out")  # published outputs: models and reports
WORK.mkdir(parents=True, exist_ok=True)
SCRATCH = pathlib.Path(tempfile.gettempdir(), "spa-scratch")  # per-listing predictions stay out of the outputs
SCRATCH.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "ml"))
commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print(json.dumps({{"code": commit, "data": DATA if ON_KAGGLE else "local copy of train.csv",
                  "script libraries": versions, "python": sys.version.split()[0]}}, indent=1))


def run(script, *args):
    """Runs one of the repository's scripts; shows its errors instead of hiding them."""
    res = subprocess.run([sys.executable, str(REPO / script), *map(str, args)], capture_output=True, text=True,
                         env=SCRIPT_ENV)
    if res.returncode:
        print(res.stdout[-3000:], res.stderr[-3000:])
        raise RuntimeError(f"{{script}} failed ({{res.returncode}})")
    return res.stdout'''

STYLE = '''import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import train  # the repository's ml/train.py

BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": SOFT, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "legend.frameon": False,
})
pd.set_option("display.precision", 3)
BANDS = ["same day", "1-7 days", "8-30 days", "31-90 days", "over 100 days"]'''

DATA_MD = """## 1. The data, in aggregate

Each listing's `AdoptionSpeed` says how soon the pet was adopted: the same day, within 1-7 days, 8-30 days,
31-90 days, or not within 100 days. The last band is the one Sponsor-a-Paw cares about most: those pets cost a
shelter the most, for the longest."""

DATA_CODE = '''df = pd.read_csv(DATA)
y = df["AdoptionSpeed"].astype(int).to_numpy()
kind = np.where(df["Type"].to_numpy() == 1, "dog", "cat")
long_wait = y == 4
print(f"{len(df):,} listings from {df['RescuerID'].nunique():,} rescuers; "
      f"{long_wait.mean():.1%} were not adopted within 100 days.")
shares = (pd.crosstab(pd.Series(kind, name="pet"), pd.Series(y, name="wait"), normalize="index")
          .rename(columns=dict(enumerate(BANDS))) * 100)
display(shares.round(1))

fig, ax = plt.subplots(figsize=(8, 3.4))
x = np.arange(len(BANDS))
for i, (pet, color) in enumerate([("dog", BLUE), ("cat", ORANGE)]):
    ax.bar(x + (i - 0.5) * 0.38, shares.loc[pet].to_numpy(), width=0.36, color=color, label=f"{pet}s")
ax.set_xticks(x, BANDS)
ax.set_ylabel("Share of listings (%)")
ax.set_title("How long listed pets waited")
ax.legend()
plt.tight_layout()
plt.show()'''

MODEL_MD = """## 2. The wait-time model

**Inputs** are only what a rescuer types into a listing form (species, age, breed and whether it is mixed, how
common the breed is, gender, colours, size, fur, vaccination, deworming, sterilisation, health, how many pets in
the listing, fee, state, photo and video counts, whether the pet has a name, description length) plus how many
listings the rescuer has. That is deliberate: the website must score a brand-new listing **in the visitor's
browser**, so it cannot use photos' pixels or text embeddings, and serving costs nothing.

**Validation**: 5-fold `GroupKFold` by `RescuerID`, out of fold. Rescuers write in a recognisable style and list
similar pets; letting one rescuer's listings sit on both sides of a split inflates every score.

**Target**: LightGBM multiclass over the five bands. The expected wait is the probability-weighted sum of band
days (0.5, 4, 19, 60, and 120 for the open "over 100 days" band, an assumption the site states)."""

TRAIN_CODE = '''log = run("ml/train.py", "--data", DATA, "--out", WORK / "model", "--report", WORK / "report.json",
          "--oof", SCRATCH / "oof.npy", "--booster", SCRATCH / "booster.txt")
print("\\n".join(line for line in log.splitlines() if line.startswith(("fold", "wrote"))))
report = json.loads((WORK / "report.json").read_text())
published = json.loads((REPO / "ml/report.json").read_text())
m, pr, ap = report["model"], report["baseline_prior"], report["baseline_age_photos"]
table = pd.DataFrame([
    ["Log loss (lower is better)", m["log_loss"], pr["log_loss"], ap["log_loss"], published["model"]["log_loss"]],
    ["Spots 100+ day waits (AUC)", m["long_stay_auc"], 0.5, ap["long_stay_auc"], published["model"]["long_stay_auc"]],
    ["Wait-band agreement (QWK)", m["qwk"], None, ap["qwk"], published["model"]["qwk"]],
    ["Mean error in expected days", m["days_mae"], pr["days_mae"], None, published["model"]["days_mae"]],
], columns=["metric", "this model", "class prior", "age + photos only", "on the website"]).set_index("metric")
display(table)
same = filecmp.cmp(WORK / "model" / "model.json", REPO / "docs/model/model.json", shallow=False)
print("The model file built here is", "identical to" if same else "DIFFERENT from", "the one the website loads.")'''

CAL_MD = """## 3. Is it calibrated, and does the ranking help sponsors?

The site shows each pet's chance of waiting past 100 days and ranks the sponsor feed by the days still uncovered.
Both only make sense if the probabilities mean what they say, and if ranking by them actually surfaces the pets
that end up waiting."""

CAL_CODE = '''oof = np.load(SCRATCH / "oof.npy")
p_long = oof[:, 4]
cal = pd.DataFrame(report["calibration_long_stay"])
order = np.argsort(-p_long)
reached = np.cumsum(long_wait[order]) / long_wait.sum() * 100
share = np.arange(1, len(y) + 1) / len(y) * 100

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
a.plot([0, 0.8], [0, 0.8], color=SOFT, lw=1, ls="--")
a.plot(cal["predicted"], cal["observed"], color=BLUE, lw=2, marker="o", ms=6)
a.set(xlabel="Predicted chance of waiting 100+ days", ylabel="Share that did", title="Calibration, by tenth")
b.plot(share, reached, color=BLUE, lw=2)
b.plot([0, 100], [0, 100], color=ORANGE, lw=2)
b.text(3, 90, "ranked by the model", color=BLUE)
b.text(58, 46, "random order", color=ORANGE)
b.set(xlabel="Listings sponsored, highest risk first (%)", ylabel="Of all 100+ day waiters reached (%)",
      title="Who the feed reaches first")
plt.tight_layout()
plt.show()
for pct in (10, 20, 30):
    print(f"Top {pct}% of listings by predicted risk reach {reached[int(len(y) * pct / 100) - 1]:.0f}% "
          f"of the pets that waited 100+ days (random order: {pct}%).")
top, bottom = cal.iloc[-1], cal.iloc[0]
print(f"Most confident tenth: predicted {top.predicted:.0%}, observed {top.observed:.0%}. "
      f"Least confident tenth: predicted {bottom.predicted:.0%}, observed {bottom.observed:.0%}.")'''

ERR_MD = """## 4. Where the model is wrong

Scores by segment show whether some pets or rescuers get a worse model. AUC is for "waited 100+ days" within the
segment; the mean error is in expected days."""

ERR_CODE = '''X, _ = train.features(df)
days_true = np.array(train.CLASS_DAYS)[y]
days_pred = oof @ np.array(train.CLASS_DAYS)
labels = json.loads((REPO / "docs/data/labels.json").read_text())
state = df["State"].astype(str).map(labels["states"]).fillna("other")
top_states = state.value_counts().index[:4]
segments = {
    "pet": pd.Series(kind),
    "age": pd.cut(df["Age"], [-1, 3, 12, 36, 10_000], labels=["0-3 months", "4-12 months", "1-3 years", "over 3 years"]),
    "photos": pd.cut(df["PhotoAmt"], [-1, 0, 2, 5, 100], labels=["none", "1-2", "3-5", "6 or more"]),
    "description": pd.cut(X["desc_words"], [-1, 20, 60, 150, 10_000], labels=["under 20 words", "20-60", "60-150", "over 150"]),
    "rescuer": pd.cut(X["rescuer_count"], [0, 1, 5, 50, 10_000], labels=["1 listing", "2-5", "6-50", "over 50"]),
    "state": state.where(state.isin(top_states), "other states"),
}
rows = []
for seg, values in segments.items():
    levels = list(values.cat.categories) if hasattr(values, "cat") else list(values.value_counts().index)
    for level in map(str, levels):
        mask = (values.astype(str) == level).to_numpy()
        ok = 0 < long_wait[mask].sum() < mask.sum()
        rows.append({"segment": seg, "group": level, "listings": int(mask.sum()),
                     "waited 100+ days": long_wait[mask].mean(),
                     "AUC (100+ days)": roc_auc_score(long_wait[mask], p_long[mask]) if ok else np.nan,
                     "mean error (days)": np.abs(days_true[mask] - days_pred[mask]).mean()})
by_segment = pd.DataFrame(rows).set_index(["segment", "group"])
display(by_segment)
worst = by_segment["AUC (100+ days)"].idxmin()
best = by_segment["AUC (100+ days)"].idxmax()
print(f"Weakest segment: {worst[0]} = {worst[1]} (AUC {by_segment.loc[worst, 'AUC (100+ days)']:.2f}); "
      f"strongest: {best[0]} = {best[1]} (AUC {by_segment.loc[best, 'AUC (100+ days)']:.2f}).")

conf = pd.DataFrame(report["confusion"]).T.reindex(index=[str(i) for i in range(5)], columns=[str(i) for i in range(5)]).fillna(0)
conf = (conf.T / conf.T.sum(axis=1).to_numpy()[:, None] * 100)  # rows: true band, % of that band
conf.index, conf.columns = [f"true: {b}" for b in BANDS], [f"predicted: {b}" for b in BANDS]
display(conf.round(1))'''

MISS_MD = """Two kinds of mistakes matter for the product. **Missed long waits** are pets the model calls low risk (bottom
fifth of predicted risk) that still waited 100+ days: they get fewer sponsors than they need. **False alarms** are
pets in the top fifth of risk that were adopted within a week: sponsors' money goes to a pet that did not need it
for long. Knowing what these listings look like says where the model needs more signal."""

MISS_CODE = '''low, high = np.quantile(p_long, [0.2, 0.8])
groups = {"all listings": np.ones(len(y), bool),
          "missed long waits": (p_long <= low) & long_wait,
          "false alarms": (p_long >= high) & (y <= 1)}
profile = pd.DataFrame({name: {
    "listings": int(m.sum()),
    "dogs (%)": (kind[m] == "dog").mean() * 100,
    "median age (months)": float(np.median(df["Age"][m])),
    "no photos (%)": (df["PhotoAmt"][m] == 0).mean() * 100,
    "median description words": float(np.median(X["desc_words"][m])),
    "single-listing rescuers (%)": (X["rescuer_count"][m] == 1).mean() * 100,
    "mixed breed (%)": X["is_mixed"][m].mean() * 100,
} for name, m in groups.items()})
display(profile.round(1))'''

WHY_MD = """## 5. What the model listens to, and the rescuer tips

Gain importance from the final model, then the same what-if the website runs for rescuers: change one thing a
rescuer controls and see how the expected wait moves. These are the model's associations, not causal effects: a
shelter that adds photos may also differ in ways the data does not show. The site words its tips accordingly."""

WHY_CODE = '''names = {"Age": "age", "rescuer_count": "rescuer's listings", "PhotoAmt": "photos", "desc_words": "description length",
         "breed_freq": "breed commonness", "Breed1": "breed", "State": "state", "Sterilized": "sterilised",
         "Quantity": "pets in listing", "Fee": "fee", "Color1": "main colour", "Color2": "second colour",
         "MaturitySize": "size when grown", "FurLength": "fur", "Gender": "gender", "Vaccinated": "vaccinated",
         "Dewormed": "dewormed", "Health": "health", "VideoAmt": "videos", "has_name": "has a name",
         "is_mixed": "mixed breed", "Type": "dog or cat"}
gain = pd.Series(report["feature_importance_gain"])
gain = (gain / gain.sum() * 100).sort_values().tail(12)
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh([names.get(k, k) for k in gain.index], gain.to_numpy(), color=BLUE, height=0.6)
ax.set(xlabel="Share of total gain (%)", title="What the wait-time model uses most")
ax.grid(axis="y", visible=False)
plt.tight_layout()
plt.show()

booster = lgb.Booster(model_file=str(SCRATCH / "booster.txt"))
class_days = np.array(train.CLASS_DAYS)
def expected(frame):
    return booster.predict(frame[train.FEATURES]) @ class_days
base = expected(X)
tips = {
    "Add photos (at least 5)": lambda f: f.assign(PhotoAmt=np.maximum(5, f["PhotoAmt"])),
    "Add a short video": lambda f: f.assign(VideoAmt=np.maximum(1, f["VideoAmt"])),
    "Write a fuller description (60+ words)": lambda f: f.assign(desc_words=np.maximum(60, f["desc_words"])),
    "Vaccinate and say so": lambda f: f.assign(Vaccinated=1),
    "Deworm and say so": lambda f: f.assign(Dewormed=1),
    "Give the pet a name": lambda f: f.assign(has_name=1),
    "Waive the adoption fee": lambda f: f.assign(Fee=0),
}
rows = []
for label, change in tips.items():
    after = change(X.copy())
    applies = (after[train.FEATURES].to_numpy() != X[train.FEATURES].to_numpy()).any(axis=1)
    saved = base - expected(after)
    rows.append({"change": label, "listings it applies to (%)": applies.mean() * 100,
                 "mean days sooner, where it applies": saved[applies].mean(),
                 "helps by 5+ days (% of those)": (saved[applies] >= 5).mean() * 100})
effects = pd.DataFrame(rows).set_index("change").sort_values("mean days sooner, where it applies", ascending=False)
display(effects.round(1))
age_by_vacc = df.groupby("Vaccinated")["Age"].median()
for label, r in effects.iterrows():
    if r["mean days sooner, where it applies"] <= 0:
        print(f"{label}: no gain on average in this data ({r['mean days sooner, where it applies']:+.1f} days).")
print(f"Vaccinated pets are older (median {age_by_vacc[1]:.0f} months, against {age_by_vacc[2]:.0f} for unvaccinated), "
      "and older pets wait longer, so the data cannot separate the two. The site shows a tip only for a pet where the "
      "model predicts at least half a day sooner, and calls tips estimates.")'''

GOAL_MD = """## 6. From days to sponsorship goals

A pet's care goal is its expected wait times a daily care cost: RM 10 for a dog and RM 6 for a cat by default
(shelters set their own). Out-of-fold predictions are used, so these are the goals the model would have set for
listings it had not seen."""

GOAL_CODE = '''per_day = np.where(kind == "dog", 10, 6)
goal = days_pred * per_day
risk_rank = pd.Series(p_long).rank(pct=True).to_numpy()
summary = pd.DataFrame({pet: {"median goal (RM)": np.median(goal[kind == pet]),
                              "90th percentile goal (RM)": np.quantile(goal[kind == pet], 0.9),
                              "median expected wait (days)": np.median(days_pred[kind == pet])}
                        for pet in ("dog", "cat")})
display(summary.round(0))
top = risk_rank > 0.8
print(f"The fifth of listings at highest risk need {goal[top].sum() / goal.sum():.0%} of all care money; "
      f"their median goal is RM {np.median(goal[top]):,.0f}, against RM {np.median(goal[~top]):,.0f} for the rest.")'''

GUARD_MD = """## 7. The donation guard, on simulated sponsorship logs

A fundraising site attracts abuse: stolen-card testing, scripts, one person posing as many sponsors. Free checks
run first in the checkout (a honeypot field, a minimum time to fill the form, 5 sponsorships per browser in 10
minutes, RM 5 to RM 2,000, a valid email). A second model scores every sponsorship that passes them against the
same browser's recent tries and holds unusual ones for review.

There is no real donation log, so `ml/guard.py` simulates 30 days: 20,000 ordinary sponsor browsers plus five abuse
patterns written by us. The Isolation Forest is fitted **without labels** on days 0-19, its threshold is set on
days 20-24 so at most 1% of ordinary sponsors are held, and days 25-29 are the test. **These numbers show that the
guard catches the patterns we simulated; they do not measure real fraud.**"""

GUARD_CODE = '''run("ml/guard.py", "--out", WORK / "guard", "--report", WORK / "guard_report.json")
g = json.loads((WORK / "guard_report.json").read_text())
cols = {"Isolation Forest": g["test"], "hand-written velocity rule": g["rule_baseline_test"],
        "forest at the rule's false-hold rate": g["test_at_rule_false_hold_rate"]}
display(pd.DataFrame({name: {
    "abuse held (%)": r["recall"] * 100,
    "abuse held after a browser's first try (%)": r["recall_after_first_try"] * 100,
    "ordinary sponsors held (%)": r["false_hold_rate"] * 100,
    "held that were abuse (%)": r["precision"] * 100,
} for name, r in cols.items()}).round(1))
kinds = list(g["test"]["recall_by_kind"])
fig, ax = plt.subplots(figsize=(8, 3.4))
yy = np.arange(len(kinds))
ax.barh(yy - 0.19, [g["test"]["recall_by_kind"][k] * 100 for k in kinds], height=0.36, color=BLUE, label="Isolation Forest")
ax.barh(yy + 0.19, [g["rule_baseline_test"]["recall_by_kind"][k] * 100 for k in kinds], height=0.36, color=ORANGE, label="velocity rule")
ax.set_yticks(yy, [k.replace("_", " ") for k in kinds])
ax.invert_yaxis()
ax.set(xlabel="Abuse tries held for review (%)",
       title=f"Held, by abuse pattern (test days). Ordinary sponsors held: forest "
             f"{g['test']['false_hold_rate']:.1%}, rule {g['rule_baseline_test']['false_hold_rate']:.1%}")
ax.title.set_fontsize(9.5)
ax.grid(axis="y", visible=False)
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()
print(f"Scored {g['log']['scored_tries']:,} simulated sponsorships ({g['log']['scored_attack_share']:.1%} abuse). "
      f"The free checks alone blocked {g['free_checks_block_rate']['card_testing']:.0%} of card-testing tries "
      f"and {g['free_checks_block_rate']['ordinary']:.1%} of ordinary ones (mostly email typos, then fixed).")'''

END_MD = """## 8. Limits

- The open band "over 100 days" is counted as 120 days in the expected wait and in care goals; the true waits in
  that band are unknown and can be much longer, so goals for long-stayers are a floor.
- The data are PetFinder.my listings from the original competition period; adoption patterns, fees and costs may
  have shifted since. The website states its assumptions next to every number.
- The model sees listing fields only (no photo pixels or text meaning), so it can run free in any browser. Photo
  quality and description tone may matter too; they are the next step if a server is ever affordable.
- What-if tips are associations in the data, not promises.
- The donation guard is measured on simulated logs, as described above. Large first gifts look like generous
  sponsors and are left to the payment provider's card checks. On a live site the guard runs where payments are
  confirmed, so a script cannot skip it.
- The website's demo pets are synthetic: no competition rows, descriptions or photos are published anywhere."""


def build(commit: str) -> nbf.NotebookNode:
  nb = nbf.v4.new_notebook()
  md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
  nb.cells = [
    md(INTRO),
    code(SETUP.format(commit=commit)),
    code(STYLE + "\nimport filecmp"),
    md(DATA_MD), code(DATA_CODE),
    md(MODEL_MD), code(TRAIN_CODE),
    md(CAL_MD), code(CAL_CODE),
    md(ERR_MD), code(ERR_CODE),
    md(MISS_MD), code(MISS_CODE),
    md(WHY_MD), code(WHY_CODE),
    md(GOAL_MD), code(GOAL_CODE),
    md(GUARD_MD), code(GUARD_CODE),
    md(END_MD),
  ]
  nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
  nb.metadata["language_info"] = {"name": "python"}
  return nb


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--commit", default=None, help="repository commit the notebook pins (default: HEAD)")
  parser.add_argument("--execute", action="store_true", help="run the notebook here (needs SPA_REPO and PF_DATA)")
  args = parser.parse_args()
  commit = args.commit or subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                         text=True, check=True).stdout.strip()
  nb = build(commit)
  if args.execute:
    from nbclient import NotebookClient
    with tempfile.TemporaryDirectory() as tmp:
      NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": tmp}}).execute()
  OUT.write_text(nbf.writes(nb))
  print(f"wrote {OUT} (pins {commit[:7]}{', executed' if args.execute else ''})")


if __name__ == "__main__":
  main()
