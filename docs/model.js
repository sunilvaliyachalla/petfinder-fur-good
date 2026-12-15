// Copyright 2026 Sunil Valiyachalla
// SPDX-License-Identifier: Apache-2.0
//
// Sponsor-a-Paw wait-time model, evaluated in the browser (no server, no API cost).
// model.json is exported by ml/train.py from a LightGBM multiclass model trained on
// the PetFinder.my Adoption Prediction data; it holds only trees and aggregates.

export const YES = 1, NO = 2, NOT_SURE = 3;

function leafValue(node, x) {
  while (Array.isArray(node)) {
    const [f, threshold, defaultLeft, missing, left, right] = node;
    let v = x[f];
    let goLeft;
    const isNaN = v === undefined || v === null || Number.isNaN(v);
    if (missing === 2 && isNaN) goLeft = !!defaultLeft;                 // NaN is "missing"
    else if (missing === 1 && (isNaN || Math.abs(v) <= 1e-35)) goLeft = !!defaultLeft; // zero is "missing"
    else goLeft = (isNaN ? 0 : v) <= threshold;
    node = goLeft ? left : right;
  }
  return node;
}

export class WaitModel {
  constructor(json) {
    this.json = json;
    this.features = json.features;
    this.k = json.num_class;
    this.trees = json.trees;
    this.classDays = json.class_days;
    this.classLabels = json.class_labels;
    this.breedFreq = json.breed_freq || {};
  }

  static async load(url = new URL("./model/model.json", import.meta.url)) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`cannot load the model (${res.status})`);
    return new WaitModel(await res.json());
  }

  /** Probabilities of the five AdoptionSpeed classes for a feature vector. */
  predictProba(x) {
    const raw = new Array(this.k).fill(0);
    for (let i = 0; i < this.trees.length; i++) raw[i % this.k] += leafValue(this.trees[i], x);
    const m = Math.max(...raw);
    const e = raw.map((r) => Math.exp(r - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  /** Model inputs from a listing as a rescuer fills it in. */
  featurize(pet) {
    const breed1 = Number(pet.breed1 || 0);
    const breed2 = Number(pet.breed2 || 0);
    const name = String(pet.name || "").trim();
    const words = String(pet.description || "").trim().split(/\s+/).filter(Boolean).length;
    const values = {
      Type: pet.type === "cat" || Number(pet.type) === 2 ? 2 : 1,
      Age: Number(pet.ageMonths ?? pet.age ?? 0),
      Breed1: breed1,
      is_mixed: breed1 === this.json.mixed_breed || (breed2 !== 0 && breed2 !== breed1) ? 1 : 0,
      breed_freq: this.breedFreq[String(breed1)] ?? 0,
      Gender: Number(pet.gender || 1),
      Color1: Number(pet.color1 || 1),
      Color2: Number(pet.color2 || 0),
      MaturitySize: Number(pet.maturitySize || 2),
      FurLength: Number(pet.furLength || 1),
      Vaccinated: Number(pet.vaccinated || NOT_SURE),
      Dewormed: Number(pet.dewormed || NOT_SURE),
      Sterilized: Number(pet.sterilized || NOT_SURE),
      Health: Number(pet.health || 1),
      Quantity: Number(pet.quantity || 1),
      Fee: Number(pet.fee || 0),
      State: Number(pet.state || 41326),
      VideoAmt: Number(pet.videos || 0),
      PhotoAmt: Number(pet.photos || 0),
      has_name: name && !/no name|unknown|^nil$/i.test(name) ? 1 : 0,
      desc_words: words,
      rescuer_count: Number(pet.rescuerListings || 1),
    };
    return this.features.map((f) => values[f]);
  }

  /** Expected wait in days, the probabilities, and the most likely band. */
  predict(pet) {
    const proba = this.predictProba(this.featurize(pet));
    const days = proba.reduce((acc, p, i) => acc + p * this.classDays[i], 0);
    const best = proba.indexOf(Math.max(...proba));
    return { proba, days, longStay: proba[this.k - 1], band: this.classLabels[best] };
  }

  /**
   * What a rescuer can change, and how many days each change would save
   * according to the model (a what-if, not a causal promise).
   */
  whatIf(pet) {
    const base = this.predict(pet).days;
    const changes = [
      ["Add photos (at least 5)", { photos: Math.max(5, Number(pet.photos || 0)) }],
      ["Add a short video", { videos: Math.max(1, Number(pet.videos || 0)) }],
      ["Write a fuller description (60+ words)", { description: padDescription(pet.description) }],
      ["Vaccinate and say so", { vaccinated: YES }],
      ["Deworm and say so", { dewormed: YES }],
      ["Give the pet a name", { name: pet.name && String(pet.name).trim() ? pet.name : "Buddy" }],
      ["Waive the adoption fee", { fee: 0 }],
    ];
    return changes
      .map(([label, patch]) => {
        const after = this.predict({ ...pet, ...patch }).days;
        return { label, daysSaved: base - after };
      })
      .filter((c) => c.daysSaved >= 0.5)
      .sort((a, b) => b.daysSaved - a.daysSaved);
  }
}

function padDescription(text) {
  const words = String(text || "").trim().split(/\s+/).filter(Boolean);
  while (words.length < 60) words.push("friendly");
  return words.join(" ");
}

/** The care cost a sponsor would cover while the pet waits (assumptions are inputs). */
export function careGoal(days, { type = "dog", dailyCost = { dog: 10, cat: 6 }, coverShare = 1 } = {}) {
  const perDay = type === "cat" || Number(type) === 2 ? dailyCost.cat : dailyCost.dog;
  return Math.round(days * perDay * coverShare);
}
