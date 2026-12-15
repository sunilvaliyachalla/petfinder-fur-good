# Copyright 2026 Sunil Valiyachalla
# SPDX-License-Identifier: Apache-2.0
"""Writes the demo site's SYNTHETIC pets and label lists (no competition rows are published).

Pets are drawn from simple, hand-set distributions (shaped like the public data's
overall mix: about 54% dogs, mostly young, many mixed breeds) with made-up names
and template descriptions. Label lists (breeds, states, colours) are generic
facts the listing form needs.

Usage: python ml/make_demo_pets.py --out docs/data
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

DOG_BREEDS = {307: "Mixed breed", 141: "Labrador Retriever", 205: "Shih Tzu", 179: "Poodle", 218: "Terrier",
              109: "Golden Retriever", 103: "German Shepherd", 20: "Beagle"}
CAT_BREEDS = {266: "Domestic short hair", 265: "Domestic medium hair", 299: "Tabby", 264: "Domestic long hair",
              292: "Siamese", 285: "Persian", 254: "Calico", 243: "American Shorthair"}
STATES = {41326: "Selangor", 41401: "Kuala Lumpur", 41327: "Pulau Pinang", 41336: "Johor", 41330: "Perak",
          41332: "Negeri Sembilan", 41324: "Melaka", 41335: "Pahang", 41325: "Kedah", 41345: "Sabah",
          41342: "Sarawak", 41361: "Terengganu", 41367: "Kelantan", 41380: "Perlis", 41415: "Labuan"}
COLORS = {1: "Black", 2: "Brown", 3: "Golden", 4: "Yellow", 5: "Cream", 6: "Gray", 7: "White"}
NAMES = ["Kopi", "Milo", "Tofu", "Mochi", "Sambal", "Belang", "Comel", "Oyen", "Putih", "Rimau", "Kuih", "Labu",
         "Teh Tarik", "Bunga", "Hitam", "Satay", "Pandan", "Durian", "Ketupat", "Bubu", "Cendol", "Roti", "Si Kecil",
         "Nasi", "Kunyit", "Ais", "Rambutan", "Mee", "Lada", "Kacang", "Biskut", "Gula", "Manja", "Tomyam",
         "Halia", "Pisang", "Lemak", "Sago", "Kelapa", "Wau"]
TRAITS = ["gentle with children", "calm indoors", "a little shy at first", "very playful", "happy to be brushed",
          "curious about everything", "quiet through the night", "fond of following people around"]
DOG_TRAITS = ["keen on long walks", "good with other dogs", "already trained to sit", "good on a lead"]
CAT_TRAITS = ["litter trained", "good with other cats", "fond of a sunny window", "happy with a scratching post"]
MORE = [
    "Rescued from the street and now waiting for a forever home with someone patient and kind.",
    "Vet checked and eating well.",
    "Happiest with a quiet routine and a warm place to sleep.",
    "Gets along with the other rescues at the foster home.",
    "The foster family can tell you all about daily habits before you meet.",
    "Adopters are asked to keep up regular vet visits.",
    "A short meet-and-greet can be arranged on weekends.",
]


def pet(i: int, rng: random.Random) -> dict:
  dog = rng.random() < 0.54
  breeds = DOG_BREEDS if dog else CAT_BREEDS
  weights = [8, 1, 1, 1, 1, 1, 1, 1] if dog else [6, 3, 1, 1, 1, 1, 1, 1]
  breed = rng.choices(list(breeds), weights=weights)[0]
  age = rng.choice([2, 3, 3, 4, 6, 8, 12, 18, 24, 36, 48, 60, 84, 108])
  photos = rng.choice([0, 1, 1, 2, 3, 3, 4, 5, 6, 8])
  words = rng.choice([8, 15, 25, 40, 70, 110])
  traits = rng.sample(TRAITS + (DOG_TRAITS if dog else CAT_TRAITS), 3)
  name = NAMES[i % len(NAMES)]
  generic = {"Mixed breed", "Domestic short hair", "Domestic medium hair", "Domestic long hair", "Tabby", "Calico",
             "Terrier", "Poodle", "Beagle"}
  kind = breeds[breed].lower() if breeds[breed] in generic else breeds[breed]  # Siamese, Persian stay capitalised
  article = "an" if kind[0].lower() in "aeiou" else "a"
  sentences = [f"{name} is {article} {kind} {'dog' if dog else 'cat'}, {traits[0]}, {traits[1]} and {traits[2]}."]
  # Whole sentences only, until the description is about the chosen length.
  for extra in rng.sample(MORE, len(MORE)):
    if len(" ".join(sentences).split()) >= words:
      break
    sentences.append(extra)
  if len(" ".join(sentences).split()) > words + 15 and len(sentences) > 1:
    sentences.pop()
  description = " ".join(sentences)
  state = rng.choices(list(STATES), weights=[30, 20, 8, 8, 6, 4, 3, 3, 3, 2, 2, 1, 1, 1, 1])[0]
  return {
      "id": f"demo-{i:03d}",
      "name": name,
      "type": "dog" if dog else "cat",
      "ageMonths": age,
      "breed1": breed,
      "breed2": 0,
      "gender": rng.choice([1, 2]),
      "color1": rng.choice(list(COLORS)),
      "color2": rng.choice([0, 0, 7, 2]),
      "maturitySize": rng.choice([1, 2, 2, 3]),
      "furLength": rng.choice([1, 1, 2, 3]),
      "vaccinated": rng.choice([1, 2, 2, 3]),
      "dewormed": rng.choice([1, 1, 2, 3]),
      "sterilized": rng.choice([1, 2, 2, 3]),
      "health": rng.choice([1, 1, 1, 1, 2]),
      "quantity": 1,
      "fee": rng.choice([0, 0, 0, 50, 100, 150]),
      "state": state,
      "videos": rng.choice([0, 0, 0, 1]),
      "photos": photos,
      "description": description,
      "rescuerListings": rng.choice([1, 2, 3, 5, 8, 15, 30]),
      "rescuer": f"Volunteer rescuer, {STATES[state]}",
      **covered(rng),
  }


def covered(rng: random.Random) -> dict:
  """Days already covered by earlier (made-up) sponsors, and how many sponsors that took."""
  days = rng.choice([0, 0, 3, 7, 12, 20])
  return {"coveredDays": days, "sponsors": 0 if not days else max(1, days // 7 + rng.choice([0, 0, 1]))}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--out", default="docs/data")
  parser.add_argument("--count", type=int, default=36)
  args = parser.parse_args()
  rng = random.Random(2027)
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  pets = [pet(i, rng) for i in range(args.count)]
  (out / "pets.json").write_text(json.dumps({"synthetic": True, "pets": pets}, indent=1))
  labels = {"dogBreeds": DOG_BREEDS, "catBreeds": CAT_BREEDS, "states": STATES, "colors": COLORS}
  (out / "labels.json").write_text(json.dumps(labels, indent=1))
  print(f"wrote {len(pets)} synthetic pets to {out}")


if __name__ == "__main__":
  main()
