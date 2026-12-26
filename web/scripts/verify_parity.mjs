import fs from 'node:fs';
import path from 'node:path';

const modelDir = path.resolve('public/models');
const model = JSON.parse(fs.readFileSync(path.join(modelDir, 'carerunway_model.json'), 'utf8'));
const fixtures = JSON.parse(fs.readFileSync(path.join(modelDir, 'carerunway_parity.json'), 'utf8'));

function sigmoid(z) {
  const c = Math.max(-40, Math.min(40, z));
  return 1 / (1 + Math.exp(-c));
}

function predictSurvival(x, tMax = 180) {
  const hazards = model.hazards.map((h) => {
    let z = h.intercept;
    for (let i = 0; i < h.weights.length; i++) z += h.weights[i] * x[i];
    return sigmoid(z);
  });
  let surv = 1;
  const probs = [];
  for (const hk of hazards) {
    probs.push(surv * hk);
    surv *= 1 - hk;
  }
  probs.push(surv);
  const mids = [0.5, 4.0, 19.0, 60.5, 0.5 * (101.0 + tMax)];
  const expDays = probs.reduce((acc, p, i) => acc + p * mids[i], 0);
  return { hazards, pLong: probs[4], expDays };
}

let maxErrH = 0;
let maxErrP = 0;
let maxErrD = 0;

for (const fx of fixtures) {
  const out = predictSurvival(fx.x, 180);
  for (let k = 0; k < 4; k++) {
    maxErrH = Math.max(maxErrH, Math.abs(out.hazards[k] - fx.expected_hazards[k]));
  }
  maxErrP = Math.max(maxErrP, Math.abs(out.pLong - fx.expected_p_long));
  maxErrD = Math.max(maxErrD, Math.abs(out.expDays - fx.expected_days));
}

console.log(`Parity checked on ${fixtures.length} real PetFinder pets:`);
console.log(`  max |Δ hazard|   = ${maxErrH.toExponential(3)}`);
console.log(`  max |Δ P(>100d)| = ${maxErrP.toExponential(3)}`);
console.log(`  max |Δ exp_days| = ${maxErrD.toExponential(3)}`);

if (maxErrH > 1e-5 || maxErrP > 1e-5 || maxErrD > 1e-3) {
  console.error('PARITY CHECK FAILED!');
  process.exit(1);
}
console.log('OK: Python <-> JS exact parity verified!');
