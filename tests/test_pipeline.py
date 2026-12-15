# Copyright 2026 Sunil Valiyachalla
# SPDX-License-Identifier: Apache-2.0
"""End-to-end test on synthetic data: train, export, and check the browser model matches Python."""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import synthetic_data  # noqa: E402


class PipelineTest(unittest.TestCase):

  def test_train_export_parity(self):
    with tempfile.TemporaryDirectory() as tmp:
      data = os.path.join(tmp, "train.csv")
      synthetic_data.make(data, n=2500)
      out = os.path.join(tmp, "model")
      report = os.path.join(tmp, "report.json")
      subprocess.run([sys.executable, str(ROOT / "ml/train.py"), "--data", data, "--out", out, "--report", report,
                      "--folds", "3"], check=True, capture_output=True)
      rep = json.loads(pathlib.Path(report).read_text())
      for key in ("qwk", "log_loss", "long_stay_auc", "days_mae"):
        self.assertIn(key, rep["model"])
      self.assertLess(rep["model"]["log_loss"], rep["baseline_prior"]["log_loss"])
      node = os.environ.get("NODE", "node")
      res = subprocess.run([node, str(ROOT / "tests/parity.mjs"), out], capture_output=True, text=True, cwd=ROOT)
      self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
      self.assertIn("PARITY OK", res.stdout)


if __name__ == "__main__":
  unittest.main()
