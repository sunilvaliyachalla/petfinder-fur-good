# Copyright 2026 Sunil Valiyachalla
# SPDX-License-Identifier: Apache-2.0
"""Cost model: fee arithmetic, and the published costs.json matches the files the site serves today."""

import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
import cost_model  # noqa: E402


class CostModelTest(unittest.TestCase):

  def test_fees(self):
    self.assertEqual(cost_model.fee(70, cost_model.SOURCES["stripe_my"]), 3.10)
    self.assertEqual(cost_model.fee(70, cost_model.SOURCES["hitpay_my_fpx"]), 1.66)
    c = cost_model.compute({"a": 1000, "b": 500}, {"guard_score_ms": 0.01})
    self.assertEqual(c["first_visit"]["bytes_gzip"], 1500)
    self.assertEqual(c["per_1000_users"]["download_mb"], 1.5)
    dog_week = next(g for g in c["gifts"] if g["amount_rm"] == 70)
    self.assertEqual(dog_week["to_shelter_card_pct"], 95.6)
    self.assertEqual(dog_week["to_shelter_fpx_pct"], 97.6)

  def test_published_costs_are_current(self):
    """Fails when a site file changed without re-running ml/cost_model.py, so the site never shows stale sizes."""
    text = (ROOT / "docs/data/costs.json").read_text()
    published = json.loads(text)["first_visit"]["files"]
    now = cost_model.measure_sizes(text)
    self.assertEqual(set(published), set(cost_model.FIRST_VISIT))
    for f in cost_model.FIRST_VISIT:
      self.assertEqual(published[f], now[f], f"{f}: run python ml/cost_model.py")
    self.assertGreaterEqual(published["data/costs.json"], cost_model.gz(text.encode()))


if __name__ == "__main__":
  unittest.main()
