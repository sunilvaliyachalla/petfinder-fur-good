# Copyright 2026 Sunil Valiyachalla
# SPDX-License-Identifier: Apache-2.0
"""Donation guard: features, the site's free checks, training, export and browser parity."""

import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
import guard  # noqa: E402


def attempt(t, amount=70.0, fill=20000.0, email="a", pet="demo-000", valid=True, honeypot=False):
  return {"t": t, "amount": amount, "fill": fill, "email": email, "pet": pet, "valid_email": valid,
          "honeypot": honeypot}


class FeatureTest(unittest.TestCase):

  def test_first_try_has_no_history(self):
    x = dict(zip(guard.FEATURES, guard.featurize([], {**attempt(1000.0), "ok": True})))
    self.assertAlmostEqual(x["log_amount"], math.log1p(70))
    self.assertAlmostEqual(x["log_fill"], math.log1p(20))
    self.assertAlmostEqual(x["log_gap"], math.log1p(guard.DAY))
    for name in ("n_10m", "n_24h", "same_amount_1h", "fails_1h"):
      self.assertEqual(x[name], 0, name)
    self.assertEqual(x["emails_24h"], 1)
    self.assertEqual(x["pets_1h"], 1)

  def test_windows_and_counts(self):
    hist = [
      {**attempt(0.0, email="a", pet="demo-001"), "ok": True},          # 2 h before: in 24 h only
      {**attempt(4500.0, email="b", pet="demo-002"), "ok": True},       # 1 h 2 min before
      {**attempt(7000.0, email="c", pet="demo-003"), "ok": False},      # blocked, 20 min before
      {**attempt(7900.0, email="c", pet="demo-004"), "ok": True},       # 5 min before
    ]
    cur = {**attempt(8200.0, email="d", pet="demo-004", fill=3000.0), "ok": True}
    x = dict(zip(guard.FEATURES, guard.featurize(hist, cur)))
    self.assertEqual(x["n_10m"], 1)
    self.assertEqual(x["n_24h"], 3)
    self.assertEqual(x["emails_24h"], 4)       # a, b, c and d; the blocked try's email is not counted twice
    self.assertEqual(x["pets_1h"], 1)          # demo-004 only (demo-002 is just over an hour ago)
    self.assertEqual(x["same_amount_1h"], 1)
    self.assertEqual(x["fails_1h"], 1)
    self.assertAlmostEqual(x["log_gap"], math.log1p(300))


class ChecksTest(unittest.TestCase):

  def test_free_checks_mirror_the_site(self):
    tries = [attempt(10.0 * i) for i in range(7)]
    tries.append(attempt(100.0, fill=2000.0))
    tries.append(attempt(110.0, honeypot=True))
    tries.append(attempt(120.0, valid=False))
    res = guard.apply_checks(tries)
    ok = [a["ok"] for a in res]
    self.assertEqual(ok[:7], [True] * 5 + [False] * 2)  # five per 10 minutes
    self.assertFalse(any(ok[7:]))
    later = guard.apply_checks([attempt(10.0 * i) for i in range(5)] + [attempt(700.0)])
    self.assertTrue(later[-1]["ok"])  # the window has moved on

  def test_simulation_is_deterministic(self):
    a = guard.simulate(seed=3, ordinary=300, attack_scale=0.2)
    b = guard.simulate(seed=3, ordinary=300, attack_scale=0.2)
    self.assertEqual(a, b)
    self.assertEqual({e["kind"] for e in a}, {"ordinary", *guard.ATTACKS})


class TrainExportTest(unittest.TestCase):

  def test_train_export_parity(self):
    with tempfile.TemporaryDirectory() as tmp:
      out = os.path.join(tmp, "model")
      report = os.path.join(tmp, "report.json")
      subprocess.run([sys.executable, str(ROOT / "ml/guard.py"), "--out", out, "--report", report,
                      "--ordinary", "4000", "--attack-scale", "1", "--trees", "40"],
                     check=True, capture_output=True)
      rep = json.loads(pathlib.Path(report).read_text())
      test = rep["test"]
      self.assertGreater(test["roc_auc"], 0.8)
      self.assertLess(test["false_hold_rate"], 0.03)
      self.assertGreater(test["recall"], 0.2)
      # Held sponsorships are mostly abuse, unlike the hand-written rule's.
      self.assertGreater(test["precision"], rep["rule_baseline_test"]["precision"])
      exported = json.loads(pathlib.Path(out, "guard.json").read_text())
      self.assertEqual(exported["features"], guard.FEATURES)
      self.assertTrue(exported["synthetic"])
      node = os.environ.get("NODE", "node")
      res = subprocess.run([node, str(ROOT / "tests/guard_parity.mjs"), out], capture_output=True, text=True, cwd=ROOT)
      self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
      self.assertIn("GUARD PARITY OK", res.stdout)


if __name__ == "__main__":
  unittest.main()
