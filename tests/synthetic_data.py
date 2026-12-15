# Copyright 2026 Sunil Valiyachalla
# SPDX-License-Identifier: Apache-2.0
"""Writes a SYNTHETIC train.csv with the Adoption Prediction schema, only to test the code paths.

Its numbers mean nothing; never report results computed on it.
"""

import sys

import numpy as np
import pandas as pd


def make(path: str, n: int = 3000, seed: int = 0) -> None:
  rng = np.random.default_rng(seed)
  photos = rng.integers(0, 12, n)
  age = rng.integers(0, 120, n)
  vacc = rng.integers(1, 4, n)
  # a made-up signal so the model has something to learn
  logit = 0.15 * age / 12 - 0.25 * photos + 0.4 * (vacc == 2) + rng.normal(0, 1, n)
  speed = np.clip(np.digitize(logit, [-2.0, -1.0, 0.0, 1.0]), 0, 4)
  df = pd.DataFrame({
      "Type": rng.integers(1, 3, n), "Name": rng.choice(["Milo", "", "No Name", "Luna"], n), "Age": age,
      "Breed1": rng.choice([265, 266, 307, 299], n), "Breed2": rng.choice([0, 0, 307], n),
      "Gender": rng.integers(1, 4, n), "Color1": rng.integers(1, 8, n), "Color2": rng.integers(0, 8, n),
      "Color3": 0, "MaturitySize": rng.integers(1, 5, n), "FurLength": rng.integers(1, 4, n),
      "Vaccinated": vacc, "Dewormed": rng.integers(1, 4, n), "Sterilized": rng.integers(1, 4, n),
      "Health": rng.integers(1, 4, n), "Quantity": rng.integers(1, 4, n), "Fee": rng.choice([0, 0, 50, 100], n),
      "State": rng.choice([41326, 41401, 41327], n), "RescuerID": rng.choice([f"r{i}" for i in range(300)], n),
      "VideoAmt": rng.integers(0, 2, n), "Description": rng.choice(["good dog", "very friendly and calm " * 8], n),
      "PetID": [f"p{i}" for i in range(n)], "PhotoAmt": photos, "AdoptionSpeed": speed,
  })
  df.to_csv(path, index=False)


if __name__ == "__main__":
  make(sys.argv[1])
