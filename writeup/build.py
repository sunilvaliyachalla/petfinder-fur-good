# Copyright 2026 Sunil Valiyachalla
# SPDX-License-Identifier: Apache-2.0
"""Writes writeup/WRITEUP.md for the Kaggle Writeup, filling every number from a run.

Sources: ml/report.json and ml/guard_report.json (the training and guard runs), docs/data/costs.json (the cost
model) and the executed notebook's printed outputs (notebook/sponsor-a-paw.ipynb). If a number cannot be found the
build fails, so the writeup can never quote a figure that no run produced. Kaggle's limit is 1,500 words.

Usage: python writeup/build.py
"""

from __future__ import annotations

import json
import pathlib
import re

import nbformat

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "writeup" / "WRITEUP.md"
MAX_WORDS = 1500

DEMO = "https://sunilvaliyachalla.github.io/petfinder-fur-good/"
REPO = "https://github.com/sunilvaliyachalla/petfinder-fur-good"
NOTEBOOK = "https://www.kaggle.com/code/sunilkumarvachalla/sponsor-a-paw-predict-the-wait-fund-the-wait"


def notebook_text() -> str:
  nb = nbformat.read(ROOT / "notebook" / "sponsor-a-paw.ipynb", as_version=4)
  parts = []
  for cell in nb.cells:
    for out in cell.get("outputs", []):
      if out.output_type == "stream":
        parts.append(out.text)
      elif "text/plain" in out.get("data", {}) and "image/png" not in out.data:
        parts.append(out.data["text/plain"])
  return "\n".join(parts)


def find(pattern: str, text: str, group: int = 1, nth: int = 0) -> str:
  hits = list(re.finditer(pattern, text))
  if len(hits) <= nth:
    raise ValueError(f"not in the run outputs: {pattern}")
  return hits[nth].group(group)


def numbers() -> dict:
  rep = json.loads((ROOT / "ml/report.json").read_text())
  guard = json.loads((ROOT / "ml/guard_report.json").read_text())
  costs = json.loads((ROOT / "docs/data/costs.json").read_text())
  nb = notebook_text()
  m, prior, simple = rep["model"], rep["baseline_prior"], rep["baseline_age_photos"]
  cal = rep["calibration_long_stay"]
  g70 = next(g for g in costs["gifts"] if g["amount_rm"] == 70)
  pct = lambda v: f"{v * 100:.0f}%"  # noqa: E731
  tip = lambda label, nth: find(re.escape(label) + r"\s+(-?[\d.]+)", nb, nth=nth)  # noqa: E731
  return {
    "rows": f"{rep['rows']:,}",
    "rescuers": find(r"listings from ([\d,]+) rescuers", nb),
    "long_share": find(r"; ([\d.]+%) were not adopted within 100 days", nb),
    "auc": f"{m['long_stay_auc']:.2f}", "auc_simple": f"{simple['long_stay_auc']:.2f}",
    "qwk": f"{m['qwk']:.2f}", "qwk_simple": f"{simple['qwk']:.2f}",
    "logloss": f"{m['log_loss']:.3f}", "logloss_prior": f"{prior['log_loss']:.3f}",
    "logloss_simple": f"{simple['log_loss']:.3f}",
    "mae": f"{m['days_mae']:.0f}", "mae_prior": f"{prior['days_mae']:.0f}",
    "cal_top_pred": pct(cal[-1]["predicted"]), "cal_top_obs": pct(cal[-1]["observed"]),
    "cal_low_pred": pct(cal[0]["predicted"]), "cal_low_obs": pct(cal[0]["observed"]),
    "reach20": find(r"Top 20% of listings by predicted risk reach (\d+%)", nb),
    "weak_seg": find(r"Weakest segment: (.+?) \(AUC", nb).replace(" = ", ": "), "weak_auc": find(r"Weakest segment: .+? \(AUC ([\d.]+)\)", nb),
    "single_all": find(r"single-listing rescuers \(%\)\s+([\d.]+)", nb),
    "single_false": find(r"single-listing rescuers \(%\)\s+[\d.]+\s+[\d.]+\s+([\d.]+)", nb),
    "fee_days": tip("Waive the adoption fee", 1), "desc_days": tip("Write a fuller description (60+ words)", 1),
    "photo_days": tip("Add photos (at least 5)", 1), "vacc_days": tip("Vaccinate and say so", 1),
    "vacc_age": find(r"Vaccinated pets are older \(median (\d+) months", nb),
    "unvacc_age": find(r"against (\d+) for unvaccinated", nb),
    "goal_dog": find(r"median goal \(RM\)\s+([\d.]+)", nb).split(".")[0],
    "goal_cat": find(r"median goal \(RM\)\s+[\d.]+\s+([\d.]+)", nb).split(".")[0],
    "top_fifth_money": find(r"highest risk need (\d+%) of all care money", nb),
    "g_recall": pct(guard["test"]["recall"]), "g_fhr": f"{guard['test']['false_hold_rate'] * 100:.1f}%",
    "g_prec": pct(guard["test"]["precision"]),
    "r_recall": pct(guard["rule_baseline_test"]["recall"]),
    "r_fhr": f"{guard['rule_baseline_test']['false_hold_rate'] * 100:.1f}%",
    "r_prec": pct(guard["rule_baseline_test"]["precision"]),
    "g_same": pct(guard["test_at_rule_false_hold_rate"]["recall"]),
    "g_later": pct(guard["test"]["recall_after_first_try"]),
    "g_tries": f"{guard['log']['scored_tries']:,}",
    "kb": f"{costs['first_visit']['kb_gzip']:.0f}", "mb": f"{costs['per_1000_users']['download_mb']:.0f}",
    "visits": f"{costs['first_visits_within_pages_allowance']:,}",
    "fee_fpx": f"{g70['fee_fpx_rm']:.2f}", "fee_card": f"{g70['fee_card_rm']:.2f}",
    "to_fpx": f"{g70['to_shelter_fpx_pct']}%", "to_card": f"{g70['to_shelter_card_pct']}%",
    "score_ms": f"{costs['guard_live']['measured_ms']['guard_score_ms']:.3f}",
    "checked": costs["checked"],
  }


TEMPLATE = """# Sponsor-a-Paw: predict the wait, fund the wait

**Live demo:** {demo} · **Notebook:** {notebook} · **Code:** {repo}

## The problem

Every day a rescue pet waits for a home costs its rescuer food and vet care. The cost is not shared evenly: in
PetFinder.my's adoption records ({rows} listings from {rescuers} rescuers), {long_share} of pets were still waiting
after 100 days. Those long-stayers cost their rescuers the most, day after day.

Sponsor-a-Paw turns a wait-time prediction into a funding plan. A model estimates how long each listed pet will
wait; the expected days times a daily care cost (RM 10 for a dog, RM 6 for a cat, set by the shelter) become the
pet's care goal; sponsors cover days; and rescuers get tips that shorten the wait itself.

## What you can do on the site

- **Sponsor the pets who will wait longest.** The feed is ranked by days still uncovered. Each pet shows its
  expected wait as a strip of day squares; sponsoring a week or a month fills them in, and the strip marks the
  days past 100. Payments run in test mode.
- **Check a listing before posting it.** A rescuer fills in the same fields as on PetFinder.my and sees the
  expected wait, the chance of each wait band, the care goal and the changes that would shorten the wait, such as
  more photos or a fuller description, each with the days it saves. Nothing typed leaves the device.
- **Trust the checkout.** Free checks stop bots, and a second model holds unusual sponsorships for review, with the
  reasons in plain words.

The demo shows made-up pets only: no competition rows, descriptions or photos are published.

## Data science

**Model.** LightGBM, five-class, on PetFinder.my's `AdoptionSpeed`, using only fields a rescuer types into a
listing form plus the rescuer's number of listings. That choice is deliberate: the site must score a brand-new pet
in the visitor's browser for free, so no photo pixels or text embeddings. The expected wait is the
probability-weighted sum of band days, counting "over 100 days" as 120 (a stated floor).

**Validation.** Five folds grouped by rescuer, out of fold. Rescuers list similar pets in a recognisable style, so
a random split would leak.

| | Model | Class prior | Age + photos only |
|---|---:|---:|---:|
| Log loss | {logloss} | {logloss_prior} | {logloss_simple} |
| Finds 100+ day waits (AUC) | {auc} | 0.50 | {auc_simple} |
| Wait-band agreement (QWK) | {qwk} | n/a | {qwk_simple} |
| Mean error, expected days | {mae} | {mae_prior} | n/a |

**Calibration and ranking.** In the tenth of listings the model rates riskiest it predicts {cal_top_pred} will wait
100+ days, and {cal_top_obs} did; in the safest tenth, {cal_low_pred} predicted against {cal_low_obs} observed. Sponsoring the 20%
of listings the model ranks riskiest reaches {reach20} of all pets that waited 100+ days, against 20% for a random
order. That is the number that matters for the feed.

**Where it is wrong.** The weakest segment is {weak_seg} (AUC {weak_auc}). False alarms (high predicted risk,
adopted within a week) come mostly from single-listing rescuers: {single_false}% of them, against {single_all}% of
all listings. We cannot tell why from these fields; one guess is that private rescuers also rehome through
friends, which no listing records.

**Rescuer tips, honestly.** The same what-if the site runs, applied to every listing: waiving the fee is worth
{fee_days} days sooner on average where it applies, a 60-word description {desc_days} days, five photos
{photo_days} days. Vaccination shows {vacc_days} days, because vaccinated pets are older (median {vacc_age} months
against {unvacc_age}), and age dominates. The site therefore shows a tip only where the model predicts a gain for
that pet, and calls tips estimates, not promises.

**Care goals.** Median goals are RM {goal_dog} for a dog and RM {goal_cat} for a cat. The riskiest fifth of
listings need {top_fifth_money} of all care money, which is why ranking matters.

## The donation guard

Fundraising sites attract stolen-card testing, scripts and people posing as many sponsors. The checkout first runs
free checks (a hidden honeypot field, at least 2.5 seconds to fill the form, five sponsorships per browser in ten
minutes, RM 5 to RM 2,000). An Isolation Forest then scores each sponsorship that passes against the same browser's
recent tries: amount, fill time, gap, number of sponsorships, receipt emails, pets, repeated amounts, blocked tries.

There is no real donation log to learn from, so we simulated 30 days ({g_tries} scored sponsorships) with five
abuse patterns we wrote ourselves, fitted the forest without labels on days 0-19, set the threshold on days 20-24
and tested on days 25-29. The forest held {g_recall} of abuse tries ({g_later} after a browser's first try) while
holding {g_fhr} of ordinary sponsors; {g_prec} of held sponsorships were abuse. A hand-written velocity rule held
{r_recall}, but also {r_fhr} of ordinary sponsors ({r_prec} of its holds were abuse). Allowed the rule's
false-hold rate, the forest holds {g_same}. Large first gifts look like generous sponsors and are not caught; they
are left to the payment provider's card checks. These figures show the guard catches the patterns we simulated,
not how it does on real fraud. The browser runs the exported forest with exact parity to Python, and a failed load
refuses the sponsorship instead of skipping the check.

## Built to be used

The site is a static page of plain HTML, CSS and JavaScript with no build step. Seven end-to-end tests run every
journey on a desktop and a phone viewport (sponsoring, the free checks, the guard holding a card-testing burst, the
guard failing to load, the rescuer checker), and unit tests check that the browser models give the Python models'
answers (largest difference under 0.00001). It has a skip link, labelled regions and a native dialog for checkout,
and its one animation is off for visitors who ask for reduced motion.

## Operating cost and margin

Prices and limits were read from the providers' pages on {checked}.

- **Hosting:** a first visit downloads {kb} KB compressed, so 1,000 visitors use {mb} MB of GitHub Pages' 100 GB
  monthly allowance (about {visits} first visits): RM 0.
- **Predictions and guard:** in the visitor's browser, RM 0 per 1,000 users. A live site would run the guard where
  payments are confirmed, in a Cloudflare Worker whose free plan allows 100,000 requests a day; scoring took
  {score_ms} ms on our test machine.
- **Payments:** only the provider's fee. On a RM 70 gift that is RM {fee_fpx} by FPX (HitPay) to RM {fee_card} by
  card (Stripe), so {to_card} to {to_fpx} reaches the shelter.

GitHub Pages hosts this test-mode demo; its terms exclude sites mainly for commercial transactions, so a live
version would serve the same files from a host that allows payments, such as Cloudflare Pages.

## Limits and next steps

The data come from PetFinder.my's original competition period; costs and patterns may have shifted. "Over 100
days" is a floor. The model sees listing fields only; photo quality and description tone may matter too. Next: a
pilot with a few rescuers to replace simulated logs with real ones, and a monthly-sponsor option that follows a pet
until adoption.
"""


def main() -> None:
  text = TEMPLATE.format(demo=DEMO, notebook=NOTEBOOK, repo=REPO, **numbers())
  words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'%.,+-]*", text))
  if words > MAX_WORDS:
    raise SystemExit(f"writeup is {words} words; the limit is {MAX_WORDS}")
  OUT.write_text(text)
  print(f"wrote {OUT} ({words} words)")


if __name__ == "__main__":
  main()
