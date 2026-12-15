# Copyright 2026 Sunil Valiyachalla
# SPDX-License-Identifier: Apache-2.0
"""Sponsor-a-Paw operating cost: what serving 1,000 users and each sponsorship costs.

Measured here: the compressed size of every file a first visit downloads, and how long the browser models take to
load and score (in Node on the build machine, a stand-in for a phone or an edge worker). Prices and limits come from
the providers' own pages, listed in SOURCES with the date they were read; change them there when they change.

Output: docs/data/costs.json, which the website's cost table reads, so the site shows exactly these numbers.

Usage: python ml/cost_model.py [--out docs/data/costs.json]
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

# Everything a first visit downloads from our host (fonts come from Google Fonts, not our bandwidth).
FIRST_VISIT = ["index.html", "styles.css", "app.js", "model.js", "guard.js", "model/model.json", "model/guard.json",
               "data/pets.json", "data/labels.json", "data/costs.json"]

CHECKED = "2026-12-15"
SOURCES = {
  "github_pages": {
    "url": "https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits",
    "facts": "Soft bandwidth limit of 100 GB per month; published sites at most 1 GB; not intended for sites primarily "
             "directed at commercial transactions.",
    "bandwidth_gb_per_month": 100,
  },
  "cloudflare_workers": {
    "url": "https://developers.cloudflare.com/workers/platform/pricing/",
    "facts": "Workers Free: 100,000 requests per day and 10 ms of CPU time per invocation; requests to static assets "
             "are free and unlimited.",
    "free_requests_per_day": 100_000,
    "free_cpu_ms": 10,
  },
  "stripe_my": {
    "url": "https://stripe.com/en-my/pricing",
    "facts": "3% + RM 1.00 per successful transaction for domestic cards.",
    "percent": 3.0, "fixed_rm": 1.00,
  },
  "hitpay_my_fpx": {
    "url": "https://www.hitpayapp.com/my/pricing",
    "facts": "FPX online banking: 1.8% + RM 0.40 per transaction.",
    "percent": 1.8, "fixed_rm": 0.40,
  },
}

# Gifts the checkout offers most often: a week or a month of care (RM 10 a day for a dog, RM 6 for a cat).
GIFTS = [("a week for a cat", 42), ("a week for a dog", 70), ("a month for a cat", 180), ("a month for a dog", 300)]

BENCH = """
import { readFileSync } from "node:fs";
import { Guard } from "./docs/guard.js";
import { WaitModel } from "./docs/model.js";
const ms = (f, n) => { const t = performance.now(); for (let i = 0; i < n; i++) f(); return (performance.now() - t) / n; };
const gtxt = readFileSync("docs/model/guard.json", "utf8"), mtxt = readFileSync("docs/model/model.json", "utf8");
const probes = JSON.parse(readFileSync("docs/model/guard_probes.json", "utf8"));
const pet = { type: "dog", ageMonths: 30, breed1: 307, photos: 2, description: "calm and friendly", vaccinated: 1 };
const g = new Guard(JSON.parse(gtxt)), m = new WaitModel(JSON.parse(mtxt));
const assess = (i) => g.assess(probes[i % probes.length].history, probes[i % probes.length].current);
ms(() => assess(1), 3000); ms(() => m.predict(pet), 1000);  // warm up
let k = 0;
console.log(JSON.stringify({
  guard_load_ms: ms(() => new Guard(JSON.parse(gtxt)), 50),
  guard_score_ms: ms(() => assess(k++), 20000),
  wait_model_load_ms: ms(() => new WaitModel(JSON.parse(mtxt)), 20),
  wait_model_predict_ms: ms(() => m.predict(pet), 3000),
}));
"""


def fee(amount: float, source: dict) -> float:
  return round(amount * source["percent"] / 100 + source["fixed_rm"], 2)


def compute(sizes: dict[str, int], timing: dict[str, float]) -> dict:
  first_visit = sum(sizes.values())
  pages = SOURCES["github_pages"]
  workers = SOURCES["cloudflare_workers"]
  gifts = []
  for label, amount in GIFTS:
    low, high = fee(amount, SOURCES["hitpay_my_fpx"]), fee(amount, SOURCES["stripe_my"])
    gifts.append({"gift": label, "amount_rm": amount, "fee_fpx_rm": low, "fee_card_rm": high,
                  "to_shelter_fpx_pct": round(100 * (amount - low) / amount, 1),
                  "to_shelter_card_pct": round(100 * (amount - high) / amount, 1)})
  return {
    "checked": CHECKED,
    "first_visit": {"files": sizes, "bytes_gzip": first_visit, "kb_gzip": round(first_visit / 1024, 1)},
    "per_1000_users": {
      "download_mb": round(first_visit * 1000 / 1e6, 1),
      "hosting_rm": 0, "predictions_rm": 0, "guard_rm": 0,
    },
    "first_visits_within_pages_allowance": int(pages["bandwidth_gb_per_month"] * 1e9 // first_visit),
    "guard_live": {
      "free_sponsorship_checks_per_day": workers["free_requests_per_day"],
      "cpu_limit_ms": workers["free_cpu_ms"],
      "measured_ms": {k: round(v, 4) for k, v in timing.items()},
    },
    "gifts": gifts,
    "sources": SOURCES,
  }


def gz(data: bytes) -> int:
  return len(gzip.compress(data, compresslevel=9, mtime=0))


def measure_sizes(costs_text: str | None = None) -> dict[str, int]:
  """Compressed size of each first-visit file; costs.json itself can be given as text (it holds these sizes)."""
  sizes = {}
  for f in FIRST_VISIT:
    path = DOCS / f
    if f == "data/costs.json" and costs_text is not None:
      sizes[f] = -(-gz(costs_text.encode()) // 100) * 100  # its own size, rounded up to 100 bytes so it settles
    elif path.exists():
      sizes[f] = gz(path.read_bytes())
    else:
      sizes[f] = 0
  return sizes


def render(costs: dict) -> str:
  return json.dumps(costs, indent=1) + "\n"


def measure_timing() -> dict[str, float]:
  res = subprocess.run(["node", "--input-type=module", "-e", BENCH], cwd=ROOT, capture_output=True, text=True,
                       check=True)
  return json.loads(res.stdout)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--out", default=str(DOCS / "data" / "costs.json"))
  args = parser.parse_args()
  timing = measure_timing()
  # costs.json lists its own size, so settle on a size that no longer changes.
  text = ""
  for _ in range(10):
    new = render(compute(measure_sizes(text), timing))
    if new == text:
      break
    text = new
  else:
    raise RuntimeError("costs.json size did not settle")
  pathlib.Path(args.out).write_text(text)
  costs = json.loads(text)
  print(json.dumps({k: costs[k] for k in ("first_visit", "per_1000_users", "first_visits_within_pages_allowance",
                                          "guard_live", "gifts")}, indent=1))


if __name__ == "__main__":
  main()
