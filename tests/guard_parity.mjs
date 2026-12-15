// Checks that the browser guard gives Python's features and scores: node tests/guard_parity.mjs <model dir>
import { readFileSync } from "node:fs";
import { Guard, featurize, hashEmail } from "../docs/guard.js";

const dir = process.argv[2] || "docs/model";
const guard = new Guard(JSON.parse(readFileSync(`${dir}/guard.json`, "utf8")));
const probes = JSON.parse(readFileSync(`${dir}/guard_probes.json`, "utf8"));
let worstX = 0, worstScore = 0, heldMismatch = 0, held = 0;
for (const p of probes) {
  const x = featurize(p.history, p.current);
  x.forEach((v, i) => (worstX = Math.max(worstX, Math.abs(v - p.x[i]))));
  const s = guard.score(p.x);
  worstScore = Math.max(worstScore, Math.abs(s - p.score));
  if ((s >= guard.threshold) !== p.held && Math.abs(p.score - guard.threshold) > 1e-6) heldMismatch++;
  if (p.held) held++;
}
const sample = probes.find((p) => p.held);
const why = sample ? guard.reasons(sample.x) : [];
const hashOk = hashEmail(" Name@Example.com ") === hashEmail("name@example.com") && hashEmail("a") !== hashEmail("b");
console.log(JSON.stringify({ probes: probes.length, held, worstX, worstScore, heldMismatch, why, hashOk }));
if (worstX > 1e-9 || worstScore > 1e-5 || heldMismatch || !hashOk || !held || !why.length) {
  console.error("GUARD PARITY FAIL");
  process.exit(1);
}
console.log("GUARD PARITY OK");
