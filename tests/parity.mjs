// Checks that the browser model gives Python's probabilities: node tests/parity.mjs <model dir>
import { readFileSync } from "node:fs";
import { WaitModel, careGoal } from "../docs/model.js";

const dir = process.argv[2] || "docs/model";
const model = new WaitModel(JSON.parse(readFileSync(`${dir}/model.json`, "utf8")));
const probes = JSON.parse(readFileSync(`${dir}/probes.json`, "utf8"));
let worst = 0;
for (const { x, proba } of probes) {
  const got = model.predictProba(model.features.map((f) => x[f]));
  got.forEach((p, i) => (worst = Math.max(worst, Math.abs(p - proba[i]))));
}
const pet = { type: "dog", ageMonths: 48, breed1: 307, photos: 1, description: "good dog", vaccinated: 2 };
const p = model.predict(pet);
const tips = model.whatIf(pet);
console.log(JSON.stringify({ probes: probes.length, worstDiff: worst, days: p.days.toFixed(1), goal: careGoal(p.days), tips: tips.slice(0, 3) }));
if (worst > 1e-5) { console.error("PARITY FAIL"); process.exit(1); }
console.log("PARITY OK");
