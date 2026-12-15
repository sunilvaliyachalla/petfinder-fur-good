# Copyright 2026 Sunil Valiyachalla
# SPDX-License-Identifier: Apache-2.0
"""Sponsor-a-Paw donation guard: anomaly scoring of sponsorship attempts.

The site already blocks the obvious abuse for free (a hidden honeypot field,
a minimum time to fill the form, 5 sponsorships per browser per 10 minutes,
amounts from RM 5 to RM 2,000, a valid receipt email). This module scores the
attempts that get past those checks and holds the unusual ones for a person
to review before they count.

There is no real donation log to learn from, so we simulate one: 30 days of
ordinary sponsors (single gifts, people who sponsor a few pets in one sitting,
email typos, autofill) plus five attack patterns we wrote ourselves:

  card_testing   bursts of small gifts that check whether stolen cards work
  bot_burst      a script that waits just past the fill-time check, steady gaps
  email_cycling  one browser, a new receipt email each time (identity farming)
  high_value     a new browser that goes straight for the largest gifts, fast
  retry_hammer   many blocked tries, then a few that get through

The results therefore show that the detector catches these patterns while
holding few ordinary sponsors; they are not a measurement of real fraud.

Detector: an Isolation Forest fitted without labels on the first 20 days of
traffic (attacks included, as in real life). The hold threshold is set on
days 20-24 so that at most 1% of ordinary sponsors are held (in production
the labels would come from reviewers and chargebacks), and everything is
reported on days 25-29. A hand-written velocity rule is the baseline.

Outputs:
  docs/model/guard.json         trees, threshold, plain-language reason ranges
  docs/model/guard_probes.json  event histories with Python's features and
                                scores, for the browser parity test
  ml/guard_report.json          metrics for the detector and the rule baseline

Usage: python ml/guard.py [--out docs/model] [--report ml/guard_report.json]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from collections import Counter

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

# Mirrors docs/app.js and docs/guard.js; change them together.
MIN_FILL_MS = 2500
RATE_COUNT = 5
TEN_MIN, HOUR, DAY = 600, 3600, 86400
DAILY_COST = {"dog": 10, "cat": 6}
PETS = [f"demo-{i:03d}" for i in range(36)]

FEATURES = [
  "log_amount",      # ln(1 + RM)
  "log_fill",        # ln(1 + seconds from opening the pet to paying)
  "log_gap",         # ln(1 + seconds since this browser's last try), 24 h when none
  "n_10m",           # sponsorships that passed the checks in the last 10 minutes
  "n_24h",           # ... in the last 24 hours
  "emails_24h",      # different receipt emails among them, this one included
  "pets_1h",         # different pets in the last hour, this one included
  "same_amount_1h",  # earlier sponsorships of exactly this amount in the last hour
  "fails_1h",        # tries the basic checks blocked in the last hour
]

# How each feature is unusual (high or low) and how the site words it.
REASONS = {
  "log_amount": ("high", "a large amount for this browser's first visit"),
  "log_fill": ("low", "the form was filled very quickly"),
  "log_gap": ("low", "it came seconds after the previous try"),
  "n_10m": ("high", "several sponsorships from this browser in 10 minutes"),
  "n_24h": ("high", "many sponsorships from this browser today"),
  "emails_24h": ("high", "several different receipt emails from this browser"),
  "pets_1h": ("high", "many different pets within an hour"),
  "same_amount_1h": ("high", "the same amount again and again"),
  "fails_1h": ("high", "several blocked tries in the last hour"),
}

TRAIN_DAYS, VALID_DAYS, TEST_DAYS = 20, 5, 5
MAX_FALSE_HOLD = 0.01


# ---------------------------------------------------------------- simulation

def _gift(rng: np.random.Generator) -> float:
  """An amount the checkout offers: a week, a month or every remaining day."""
  per = DAILY_COST["dog"] if rng.random() < 0.6 else DAILY_COST["cat"]
  r = rng.random()
  days = 7 if r < 0.55 else 30 if r < 0.85 else int(rng.integers(10, 131))
  return float(days * per)


def _human_fill(rng: np.random.Generator) -> float:
  """Milliseconds a person takes: most read and type; some use autofill."""
  median, sigma = (7000, 0.4) if rng.random() < 0.3 else (20000, 0.5)
  return float(math.exp(rng.normal(math.log(median), sigma)))


def _browse(rng: np.random.Generator) -> float:
  return float(math.exp(rng.normal(math.log(40), 0.7)))


def _attempt(t, amount, fill, email, pet, valid=True, honeypot=False):
  return {"t": float(t), "amount": float(amount), "fill": float(fill), "email": email, "pet": pet,
          "valid_email": valid, "honeypot": honeypot}


def _ordinary(rng, dev, horizon):
  out = []
  t = rng.uniform(0, horizon)
  emails = [f"{dev}.a"] + ([f"{dev}.b"] if rng.random() < 0.05 else [])
  for s in range(int(rng.choice([1, 2, 3], p=[0.8, 0.15, 0.05]))):
    if s:
      t += rng.exponential(3 * DAY)
    k = int(rng.choice([1, 2, 3, 4, 5], p=[0.85, 0.10, 0.03, 0.015, 0.005]))
    for pet in rng.choice(PETS, size=k, replace=False):
      fill = _human_fill(rng)
      t += _browse(rng) + fill / 1000
      email = emails[int(rng.integers(len(emails)))]
      if rng.random() < 0.04:  # an email typo, fixed a little later in the same form
        out.append(_attempt(t, amount := _gift(rng), fill, email + "@typo", pet, valid=False))
        gap = rng.uniform(10, 40)
        t, fill = t + gap, fill + gap * 1000
        out.append(_attempt(t, amount, fill, email, pet))
      else:
        out.append(_attempt(t, _gift(rng), fill, email, pet))
  return out


def _card_testing(rng, dev, horizon):
  t = rng.uniform(0, horizon)
  amount = 42.0 if rng.random() < 0.7 else 70.0  # the smallest gift the checkout offers
  cycle = rng.random() < 0.6
  out = []
  for i in range(int(rng.integers(4, 13))):
    t += rng.uniform(8, 45)
    out.append(_attempt(t, amount, rng.uniform(2600, 5000), f"{dev}.{i if cycle else 0}", str(rng.choice(PETS))))
  return out


def _bot_burst(rng, dev, horizon):
  t = rng.uniform(0, horizon)
  amount, naive = _gift(rng), rng.random() < 0.3
  out = []
  for _ in range(int(rng.integers(4, 11))):
    t += max(5.0, rng.normal(35, 3))
    fill = max(MIN_FILL_MS + 50, rng.normal(2900, 150))
    out.append(_attempt(t, amount, fill, f"{dev}.0", str(rng.choice(PETS)), honeypot=naive))
  return out


def _email_cycling(rng, dev, horizon):
  t = rng.uniform(0, horizon)
  out = []
  for i, pet in enumerate(rng.choice(PETS, size=int(rng.integers(4, 9)), replace=False)):
    t += math.exp(rng.normal(math.log(240), 0.5))
    fill = math.exp(rng.normal(math.log(12000), 0.3))
    out.append(_attempt(t, 7 * DAILY_COST["cat" if rng.random() < 0.5 else "dog"], fill, f"{dev}.{i}", pet))
  return out


def _high_value(rng, dev, horizon):
  t = rng.uniform(0, horizon)
  per = DAILY_COST["dog"] if rng.random() < 0.7 else DAILY_COST["cat"]
  out = []
  for pet in rng.choice(PETS, size=int(rng.choice([1, 2, 3], p=[0.5, 0.3, 0.2])), replace=False):
    t += rng.uniform(20, 120)
    out.append(_attempt(t, per * int(rng.integers(90, 131)), rng.uniform(3000, 6000), f"{dev}.0", pet))
  return out


def _retry_hammer(rng, dev, horizon):
  t = rng.uniform(0, horizon)
  out = []
  for i in range(int(rng.integers(3, 10))):
    t += rng.uniform(5, 30)
    if rng.random() < 0.5:
      out.append(_attempt(t, _gift(rng), rng.uniform(500, 2400), f"{dev}.0", str(rng.choice(PETS))))
    else:
      out.append(_attempt(t, _gift(rng), rng.uniform(3000, 9000), f"{dev}.bad{i}", str(rng.choice(PETS)), valid=False))
  for _ in range(int(rng.integers(1, 5))):
    t += rng.uniform(10, 60)
    out.append(_attempt(t, _gift(rng), rng.uniform(2600, 6000), f"{dev}.0", str(rng.choice(PETS))))
  return out


ATTACKS = {
  "card_testing": (_card_testing, 40),
  "bot_burst": (_bot_burst, 30),
  "email_cycling": (_email_cycling, 30),
  "high_value": (_high_value, 40),
  "retry_hammer": (_retry_hammer, 30),
}


def apply_checks(attempts: list[dict]) -> list[dict]:
  """The site's free checks, in time order for one browser: sets `ok` on each try."""
  passed: list[float] = []
  for a in sorted(attempts, key=lambda a: a["t"]):
    recent = [t for t in passed if a["t"] - t < TEN_MIN]
    a["ok"] = (not a["honeypot"] and a["fill"] >= MIN_FILL_MS and a["valid_email"] and len(recent) < RATE_COUNT)
    if a["ok"]:
      passed.append(a["t"])
  return sorted(attempts, key=lambda a: a["t"])


def simulate(seed: int = 7, days: int = 30, ordinary: int = 8000, attack_scale: float = 1.0) -> list[dict]:
  """One browser per device; returns every try with its device, kind and check result."""
  rng = np.random.default_rng(seed)
  horizon = days * DAY
  devices = [("ordinary", f"o{i}", _ordinary(rng, f"o{i}", horizon)) for i in range(ordinary)]
  for kind, (make, n) in ATTACKS.items():
    for i in range(max(1, round(n * attack_scale))):
      devices.append((kind, f"{kind[0]}{i}", make(rng, f"{kind}{i}", horizon)))
  log = []
  for kind, dev, attempts in devices:
    for a in apply_checks(attempts):
      if a["t"] < horizon:
        log.append({**a, "device": dev, "kind": kind})
  return sorted(log, key=lambda a: (a["t"], a["device"]))


# ---------------------------------------------------------------- features

def featurize(history: list[dict], cur: dict) -> list[float]:
  """Features of try `cur` from the same browser's earlier tries (docs/guard.js mirrors this).

  Each try is {t (seconds), amount, fill (ms), email, pet, ok}.
  """
  def within(a, span):
    return cur["t"] - a["t"] < span
  ok = [a for a in history if a["ok"]]
  gap = cur["t"] - history[-1]["t"] if history else DAY
  return [
    math.log1p(cur["amount"]),
    math.log1p(cur["fill"] / 1000),
    math.log1p(min(max(gap, 0.0), DAY)),
    sum(within(a, TEN_MIN) for a in ok),
    sum(within(a, DAY) for a in ok),
    len({a["email"] for a in ok if within(a, DAY)} | {cur["email"]}),
    len({a["pet"] for a in ok if within(a, HOUR)} | {cur["pet"]}),
    sum(within(a, HOUR) and a["amount"] == cur["amount"] for a in ok),
    sum(within(a, HOUR) and not a["ok"] for a in history),
  ]


def feature_table(log: list[dict]):
  """Features for every try that passed the free checks (the ones the guard scores)."""
  by_device: dict[str, list[dict]] = {}
  rows, meta = [], []
  for a in log:
    hist = by_device.setdefault(a["device"], [])
    if a["ok"]:
      rows.append(featurize(hist, a))
      meta.append((a["t"], a["kind"], not hist))
    hist.append(a)
  t = np.array([m[0] for m in meta])
  kind = np.array([m[1] for m in meta])
  first = np.array([m[2] for m in meta], dtype=bool)
  return np.array(rows, dtype=np.float64), t, kind, first


# ---------------------------------------------------------------- evaluation

def scores(forest: IsolationForest, X: np.ndarray) -> np.ndarray:
  """Anomaly score in (0, 1]; higher is more unusual (sklearn's score_samples, sign flipped)."""
  return -forest.score_samples(X)


def threshold_for(score: np.ndarray, attack: np.ndarray, max_false_hold: float) -> float:
  """Lowest threshold that holds at most `max_false_hold` of ordinary tries."""
  normal = np.sort(score[~attack])
  allowed = int(math.floor(max_false_hold * len(normal)))
  # Hold when score >= threshold: put it just above the (allowed+1)-th highest ordinary score.
  cut = normal[len(normal) - allowed - 1]
  return float(np.nextafter(cut, np.inf))


def summarize(held: np.ndarray, attack: np.ndarray, kind: np.ndarray, first: np.ndarray,
              score: np.ndarray | None = None) -> dict:
  tp = int((held & attack).sum())
  later = attack & ~first
  out = {
    "tries": int(len(held)),
    "attack_tries": int(attack.sum()),
    "held": int(held.sum()),
    "recall": tp / max(1, int(attack.sum())),
    "precision": tp / max(1, int(held.sum())),
    "false_hold_rate": float((held & ~attack).sum() / max(1, int((~attack).sum()))),
    # A browser's very first try has no history to judge; how many of the later ones are held:
    "recall_after_first_try": float(held[later].mean()) if later.any() else 0.0,
    "recall_by_kind": {k: float(held[kind == k].mean()) for k in ATTACKS if (kind == k).any()},
  }
  if score is not None:
    out["roc_auc"] = float(roc_auc_score(attack, score))
    out["pr_auc"] = float(average_precision_score(attack, score))
  return out


def rule_baseline(X: np.ndarray) -> np.ndarray:
  """A sensible hand-written velocity rule, for comparison."""
  f = {name: X[:, i] for i, name in enumerate(FEATURES)}
  return (f["n_10m"] >= 2) | (f["emails_24h"] >= 3) | (f["fails_1h"] >= 2)


# ---------------------------------------------------------------- export

def _c(n: int) -> float:
  """Average path length of an unsuccessful search in a binary search tree of n points."""
  if n <= 1:
    return 0.0
  if n == 2:
    return 1.0
  return 2.0 * (math.log(n - 1.0) + np.euler_gamma) - 2.0 * (n - 1.0) / n


def _f32_floor(x: float) -> float:
  """The largest float32 <= x, as the shortest number that reads back as it.

  A float32 input compares with it exactly as with x, and the JSON stays short.
  """
  f = np.float32(x)
  if float(f) > x:
    f = np.nextafter(f, np.float32(-np.inf))
  return float(np.format_float_positional(f, unique=True, trim="-"))


def export_forest(forest: IsolationForest) -> list[dict]:
  """Each tree as preorder arrays: left child is the next node; leaves carry depth + c(n)."""
  trees = []
  for est, cols in zip(forest.estimators_, forest.estimators_features_):
    tr = est.tree_
    depth = np.zeros(tr.node_count, dtype=int)
    feat, thr, right = [], [], []
    for i in range(tr.node_count):
      left = tr.children_left[i]
      if left == -1:
        feat.append(-1)
        thr.append(round(depth[i] + _c(int(tr.n_node_samples[i])), 6))
        right.append(0)
      else:
        assert left == i + 1, "expected a depth-first tree"
        depth[left] = depth[tr.children_right[i]] = depth[i] + 1
        feat.append(int(cols[tr.feature[i]]))
        thr.append(_f32_floor(float(tr.threshold[i])))
        right.append(int(tr.children_right[i]))
    trees.append({"f": feat, "t": thr, "r": right})
  return trees


def forest_score(trees: list[dict], norm: float, x: list[float]) -> float:
  """The exported forest scored the way docs/guard.js does it (float32 inputs)."""
  x32 = [float(np.float32(v)) for v in x]
  total = 0.0
  for tr in trees:
    i = 0
    while tr["f"][i] != -1:
      thr = float(np.float32(float(tr["t"][i])))
      i = i + 1 if x32[tr["f"][i]] <= thr else tr["r"][i]
    total += float(tr["t"][i])
  return 2.0 ** (-total / len(trees) / norm)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--out", default="docs/model")
  parser.add_argument("--report", default="ml/guard_report.json")
  parser.add_argument("--seed", type=int, default=7)
  parser.add_argument("--ordinary", type=int, default=20000, help="ordinary sponsor browsers in 30 days")
  parser.add_argument("--attack-scale", type=float, default=2.5, help="multiplies the number of attack campaigns")
  parser.add_argument("--trees", type=int, default=100)
  parser.add_argument("--max-samples", type=int, default=256)
  args = parser.parse_args()

  log = simulate(seed=args.seed, ordinary=args.ordinary, attack_scale=args.attack_scale)
  X, t, kind, first = feature_table(log)
  attack = kind != "ordinary"
  day = t / DAY
  train = day < TRAIN_DAYS
  valid = (day >= TRAIN_DAYS) & (day < TRAIN_DAYS + VALID_DAYS)
  test = day >= TRAIN_DAYS + VALID_DAYS

  forest = IsolationForest(n_estimators=args.trees, max_samples=args.max_samples, random_state=args.seed)
  forest.fit(X[train])
  s = scores(forest, X)
  thr = threshold_for(s[valid], attack[valid], MAX_FALSE_HOLD)

  # Reason ranges: the 1st or 99th percentile of the training tries the guard lets through
  # (no labels needed; the abuse mixed into the traffic would otherwise widen them).
  ranges = {}
  passed = X[train & (s < thr)]
  for i, name in enumerate(FEATURES):
    side, text = REASONS[name]
    q = float(np.quantile(passed[:, i], 0.01 if side == "low" else 0.99))
    ranges[name] = {"side": side, "limit": round(q, 6), "text": text}

  tries = Counter(a["kind"] for a in log)
  blocked = Counter(a["kind"] for a in log if not a["ok"])
  report = {
    "note": "Synthetic sponsorship logs with attack patterns written by us; shows the detector catches those "
            "patterns, not how it does on real fraud.",
    "seed": args.seed,
    "ordinary_browsers": args.ordinary,
    "attack_scale": args.attack_scale,
    "days": {"train": TRAIN_DAYS, "valid": VALID_DAYS, "test": TEST_DAYS},
    "log": {"tries": len(log), "by_kind": dict(tries), "blocked_by_free_checks": dict(blocked),
            "scored_tries": int(len(X)), "scored_attack_share": float(attack.mean())},
    "free_checks_block_rate": {k: blocked[k] / tries[k] for k in tries},
    "forest": {"trees": args.trees, "max_samples": args.max_samples, "threshold": thr,
               "max_false_hold_valid": MAX_FALSE_HOLD},
    "valid": summarize(s[valid] >= thr, attack[valid], kind[valid], first[valid], s[valid]),
    "test": summarize(s[test] >= thr, attack[test], kind[test], first[test], s[test]),
    "rule_baseline_test": summarize(rule_baseline(X[test]), attack[test], kind[test], first[test]),
  }
  # Like for like: the forest's recall when allowed as many false holds as the rule makes.
  rule_fhr = report["rule_baseline_test"]["false_hold_rate"]
  thr_rule = threshold_for(s[valid], attack[valid], rule_fhr)
  report["test_at_rule_false_hold_rate"] = summarize(s[test] >= thr_rule, attack[test], kind[test], first[test])

  trees = export_forest(forest)
  norm = _c(int(forest.max_samples_))
  guard = {
    "version": 1,
    "synthetic": True,
    "features": FEATURES,
    "norm": norm,
    "threshold": thr,
    "limits": {"min_fill_ms": MIN_FILL_MS, "rate_count": RATE_COUNT, "rate_window_s": TEN_MIN},
    "reasons": ranges,
    "metrics": {k: report["test"][k] for k in ("recall", "false_hold_rate", "precision", "roc_auc", "pr_auc")},
    "trees": trees,
  }

  # Probes: real histories from the log (ordinary and attacks), scored by sklearn.
  rng = np.random.default_rng(args.seed + 1)
  by_device: dict[str, list[dict]] = {}
  for a in log:
    by_device.setdefault(a["device"], []).append(a)
  picks = []
  for k in ["ordinary", *ATTACKS]:
    devs = [d for d, ev in by_device.items() if ev[0]["kind"] == k and any(e["ok"] for e in ev)]
    picks += list(rng.choice(devs, size=min(6, len(devs)), replace=False))
  probes = []
  keep = ("t", "amount", "fill", "email", "pet", "ok")
  for d in picks:
    ev = [{k: e[k] for k in keep} for e in by_device[d]]
    last = max(i for i, e in enumerate(ev) if e["ok"])
    x = featurize(ev[:last], ev[last])
    sk = float(scores(forest, np.array([x]))[0])
    exp = forest_score(trees, norm, x)
    assert abs(sk - exp) < 1e-5, (sk, exp)
    probes.append({"history": ev[:last], "current": ev[last], "x": x, "score": sk, "held": sk >= thr})

  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  (out / "guard.json").write_text(json.dumps(guard, separators=(",", ":")))
  (out / "guard_probes.json").write_text(json.dumps(probes, indent=1))
  pathlib.Path(args.report).write_text(json.dumps(report, indent=2))
  size = (out / "guard.json").stat().st_size
  print(json.dumps({"guard_kb": round(size / 1024), "test": report["test"], "rule": report["rule_baseline_test"]},
                   indent=1))


if __name__ == "__main__":
  main()
