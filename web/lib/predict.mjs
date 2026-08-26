/**
 * The model arithmetic, in one place.
 *
 * A fitted linear model is a dot product and a fitted logistic model is a dot
 * product behind a sigmoid, so the browser can run both without a server, an
 * API, or any ML runtime — given the scaler statistics, the category
 * vocabulary and the coefficients that `scripts/export_web_artifacts.py`
 * exports.
 *
 * This file is plain JavaScript rather than TypeScript for one reason: CI runs
 * it under bare `node` against golden fixtures produced by scikit-learn (see
 * `scripts/check-predict.mjs`), so the code the page ships is the code that
 * gets verified. A second, TypeScript-only implementation would be a second
 * thing to keep correct.
 *
 * @typedef {{kind: "numeric", column: string, median: number, mean: number, scale: number}
 *          |{kind: "category", column: string, category: string}} LayoutEntry
 * @typedef {{coef: number[], intercept: number}} Coefficients
 */

/**
 * Turn one diamond into the feature vector the coefficients expect.
 *
 * Walks `layout` in order. It deliberately does not iterate the model file's
 * `categorical` object: those files are written with sorted keys, so that
 * object arrives alphabetically ordered (clarity, color, cut) while the
 * coefficients are ordered as fitted (cut, color, clarity). Building the
 * one-hot block from key order transposes it and yields a confident,
 * plausible, wrong answer.
 *
 * @param {LayoutEntry[]} layout
 * @param {Record<string, number | string | null | undefined>} row
 * @returns {number[]}
 */
export function featureVector(layout, row) {
  return layout.map((entry) => {
    if (entry.kind === "numeric") {
      const raw = row[entry.column];
      // A blank input is a missing measurement, and missing measurements are
      // filled with the median the pipeline learned from the training rows —
      // the same value scikit-learn's SimpleImputer would use.
      const value =
        raw === null || raw === undefined || raw === "" || Number.isNaN(Number(raw))
          ? entry.median
          : Number(raw);
      return (value - entry.mean) / entry.scale;
    }
    return String(row[entry.column]) === entry.category ? 1 : 0;
  });
}

/**
 * @param {number[]} vector
 * @param {Coefficients} model
 * @returns {number}
 */
export function linearCombination(vector, model) {
  if (vector.length !== model.coef.length) {
    throw new Error(
      `feature vector has ${vector.length} entries but the model has ${model.coef.length} coefficients`,
    );
  }
  let total = model.intercept;
  for (let i = 0; i < vector.length; i += 1) total += vector[i] * model.coef[i];
  return total;
}

/** @param {number} z */
export function sigmoid(z) {
  // Split by sign so a large positive z does not overflow Math.exp.
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

/**
 * Every prediction the page shows, for one diamond.
 *
 * @param {any} model parsed model.json
 * @param {Record<string, number | string | null | undefined>} row
 */
export function predict(model, row) {
  const regressionVector = featureVector(model.regression.layout, row);
  // The classifier was fit on a different (stratified) split, so it carries its
  // own scaler. Reusing the regression vector here silently applies one model's
  // standardization to another model's coefficients.
  const classificationVector = featureVector(model.classification.layout, row);

  return {
    linear: linearCombination(regressionVector, model.regression.linear),
    logTarget: Math.expm1(
      linearCombination(regressionVector, model.regression.log_target),
    ),
    probability: sigmoid(
      linearCombination(classificationVector, model.classification.logistic),
    ),
  };
}

/**
 * The terms that moved this particular prediction the most.
 *
 * Contribution is coefficient x feature value, which is what the model
 * actually added up — not the coefficient alone. A large coefficient on a
 * feature sitting at its mean contributes nothing.
 *
 * @param {any} model
 * @param {Record<string, number | string | null | undefined>} row
 * @param {number} count
 */
export function contributions(model, row, count = 6) {
  const vector = featureVector(model.regression.layout, row);
  const { coef } = model.regression.linear;
  return model.regression.columns
    .map((/** @type {string} */ name, /** @type {number} */ index) => ({
      name,
      value: vector[index] * coef[index],
    }))
    .filter((term) => Math.abs(term.value) > 1e-9)
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, count);
}
