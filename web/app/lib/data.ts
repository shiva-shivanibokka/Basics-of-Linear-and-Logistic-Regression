// The artifacts are imported rather than fetched.
//
// They are small, committed, and never change after a build, so bundling them
// removes a loading state, a network failure path, and the possibility of the
// page rendering before its numbers arrive. `scripts/export_web_artifacts.py
// --check` keeps them from going stale.

import chartsJson from "../../public/charts.json";
import headlineJson from "../../public/headline.json";
import modelJson from "../../public/model.json";

export type LayoutEntry =
  | { kind: "numeric"; column: string; median: number; mean: number; scale: number }
  | { kind: "category"; column: string; category: string };

export type Coefficients = { coef: number[]; intercept: number };

export type ModelFile = {
  numeric: string[];
  categorical: Record<string, { categories: string[]; dropped: string }>;
  ranges: Record<string, { min: number; max: number; default: number; step: number }>;
  price_threshold: number;
  regression: {
    layout: LayoutEntry[];
    columns: string[];
    linear: Coefficients;
    log_target: Coefficients;
  };
  classification: {
    layout: LayoutEntry[];
    columns: string[];
    logistic: Coefficients;
  };
};

export type Headline = {
  dataset: {
    rows: number;
    features: number;
    impossible_rows: number;
    missing_cells: number;
    train_rows: number;
    test_rows: number;
  };
  regression_baseline: { r2: number; rmse: number; n_test: number };
  regression_log_target: { r2: number; rmse: number };
  regression_log_target_uncleaned: { r2: number; rmse: number };
  classification: { accuracy: number; n_test: number; threshold: number };
  classification_probabilities: {
    precision: number;
    recall: number;
    f1: number;
    roc_auc: number;
    log_loss: number;
  };
  confusion: { tn: number; fp: number; fn: number; tp: number };
};

export type Coefficient = { name: string; value: number; kind: "numeric" | "category" };

export type Charts = {
  scatter: { actual: number[]; baseline: number[]; log_target: number[] };
  roc: number[][];
  sweep: { t: number; tp: number; fp: number; fn: number; tn: number }[];
  coefficients: { linear: Coefficient[]; logistic: Coefficient[] };
  impossible_rows: {
    carat: number; cut: string; x: number; y: number; z: number; price: number;
  }[];
  leakage: {
    by_size: { n: number; correct: number; leaky: number; worst_gap: number }[];
    target_leak: { correct: number; leaky: number };
    threshold: {
      train_median: number;
      all_median: number;
      seeds_checked: number;
      seeds_where_medians_differ: number;
    };
  };
};

export const model = modelJson as unknown as ModelFile;
export const headline = headlineJson as unknown as Headline;
export const charts = chartsJson as unknown as Charts;

// ── formatting ────────────────────────────────────────────────────────────────

export const dollars = (value: number, decimals = 0) =>
  value.toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });

export const percent = (value: number, decimals = 1) => `${(value * 100).toFixed(decimals)}%`;

/** Never round a probability all the way to certainty.
 *
 * `(0.99997 * 100).toFixed(1)` is "100.0", which claims the model is sure when
 * it is not. A model that is 99.997% confident should say so, and one that is
 * one-in-a-million should not display as 0.0%.
 */
export const probabilityLabel = (value: number) => {
  if (value >= 1) return "100%";
  if (value >= 0.9995) return ">99.9%";
  if (value > 0 && value < 0.0005) return "<0.1%";
  return percent(value, 1);
};

/** Turn `clarity_VVS1` into `clarity — VVS1` for a chart axis. */
export const prettyFeature = (name: string) => name.replace("_", " — ");
