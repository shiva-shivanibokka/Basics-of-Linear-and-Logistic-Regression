/**
 * Prove the browser's arithmetic matches scikit-learn's.
 *
 * The page predicts from exported coefficients rather than calling a model
 * server, which is only honest if it gets the same answers. `fixtures.json`
 * holds real diamonds and the numbers scikit-learn produced for them, and this
 * script re-predicts each one with the exact code the page ships.
 *
 * It has caught, in this order: a one-hot block built from the JSON file's
 * sorted key order instead of the fitted column order; scaler statistics
 * rounded so hard that predictions drifted by half a cent; and the classifier
 * being handed the regression model's standardization, which is wrong
 * everywhere and badly wrong near probability 0 or 1.
 *
 * Run: node scripts/check-predict.mjs
 */

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { predict } from "../lib/predict.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const load = (name) =>
  JSON.parse(readFileSync(join(here, "..", "public", name), "utf8"));

const model = load("model.json");
const fixtures = load("fixtures.json");

// Relative, because a price near $500 and a probability near 1e-5 cannot share
// an absolute tolerance. 1e-9 is far tighter than anything a reader could see
// and still loose enough for double-precision addition ordering.
const TOLERANCE = 1e-9;

const failures = [];

if (!fixtures.some((c) => Object.values(c.input).some((v) => v === null))) {
  failures.push(
    "no fixture has a missing measurement, so the imputation branch is never exercised",
  );
}

for (const [index, fixture] of fixtures.entries()) {
  const got = predict(model, fixture.input);
  const expected = {
    linear: fixture.linear,
    logTarget: fixture.log_target,
    probability: fixture.logistic,
  };

  for (const key of Object.keys(expected)) {
    const scale = Math.max(Math.abs(expected[key]), 1e-12);
    const drift = Math.abs(got[key] - expected[key]) / scale;
    if (!(drift <= TOLERANCE)) {
      failures.push(
        `case ${index} ${key}: scikit-learn ${expected[key]}, this code ${got[key]} ` +
          `(relative drift ${drift.toExponential(2)})`,
      );
    }
  }
}

if (failures.length > 0) {
  console.error("The page does not reproduce scikit-learn:\n  " + failures.join("\n  "));
  console.error(
    "\nIf the models changed, re-run: python scripts/export_web_artifacts.py",
  );
  process.exit(1);
}

console.log(
  `check-predict: ${fixtures.length} diamonds re-predicted in the browser's own code, ` +
    `all three models agree with scikit-learn to ${TOLERANCE}.`,
);
