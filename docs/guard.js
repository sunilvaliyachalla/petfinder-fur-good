// Copyright 2026 Sunil Valiyachalla
// SPDX-License-Identifier: Apache-2.0
// Donation guard: scores a sponsorship attempt against this browser's recent tries and
// holds unusual ones for review. Mirrors ml/guard.py (featurize, forest_score).

const TEN_MIN = 600, HOUR = 3600, DAY = 86400;

/**
 * Features of try `cur` from the same browser's earlier tries.
 * A try is { t (seconds), amount (RM), fill (ms), email, pet, ok }.
 */
export function featurize(history, cur) {
  const within = (a, span) => cur.t - a.t < span;
  const ok = history.filter((a) => a.ok);
  const gap = history.length ? cur.t - history[history.length - 1].t : DAY;
  const emails = new Set(ok.filter((a) => within(a, DAY)).map((a) => a.email));
  emails.add(cur.email);
  const pets = new Set(ok.filter((a) => within(a, HOUR)).map((a) => a.pet));
  pets.add(cur.pet);
  return [
    Math.log1p(cur.amount),
    Math.log1p(cur.fill / 1000),
    Math.log1p(Math.min(Math.max(gap, 0), DAY)),
    ok.filter((a) => within(a, TEN_MIN)).length,
    ok.filter((a) => within(a, DAY)).length,
    emails.size,
    pets.size,
    ok.filter((a) => within(a, HOUR) && a.amount === cur.amount).length,
    history.filter((a) => within(a, HOUR) && !a.ok).length,
  ];
}

export class Guard {
  constructor(json) {
    this.json = json;
    this.features = json.features;
    this.threshold = json.threshold;
    this.norm = json.norm;
    // Inputs and split points compare as float32, as in the Python model.
    this.trees = json.trees.map((tr) => ({ f: Int16Array.from(tr.f), t: Float32Array.from(tr.t), r: Uint16Array.from(tr.r), leaf: tr.t }));
  }

  /** Anomaly score in (0, 1]; higher is more unusual. */
  score(x) {
    const x32 = Float32Array.from(x);
    let total = 0;
    for (const tr of this.trees) {
      let i = 0;
      while (tr.f[i] !== -1) i = x32[tr.f[i]] <= tr.t[i] ? i + 1 : tr.r[i];
      total += tr.leaf[i];
    }
    return 2 ** (-total / this.trees.length / this.norm);
  }

  /** Plain-language reasons: the features outside the range of ordinary traffic. */
  reasons(x) {
    const out = [];
    this.features.forEach((name, i) => {
      const r = this.json.reasons[name];
      if (!r) return;
      if ((r.side === "high" && x[i] > r.limit) || (r.side === "low" && x[i] < r.limit)) out.push(r.text);
    });
    return out;
  }

  assess(history, cur) {
    const x = featurize(history, cur);
    const score = this.score(x);
    return { x, score, held: score >= this.threshold, reasons: this.reasons(x) };
  }
}

/** FNV-1a hash, so the browser keeps no receipt email in plain text. */
export function hashEmail(email) {
  let h = 0x811c9dc5;
  for (const ch of String(email).trim().toLowerCase()) {
    h ^= ch.codePointAt(0);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}
