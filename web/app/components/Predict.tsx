"use client";

import { useMemo, useState } from "react";

import { contributions, predict } from "../../lib/predict.mjs";
import { dollars, headline, model, prettyFeature, probabilityLabel } from "../lib/data";
import { Choice, Slider, Tip } from "./ui";

const NUMERIC_LABELS: Record<string, string> = {
  carat: "Carat (weight)",
  depth: "Depth %",
  table: "Table %",
  x: "Length (mm)",
  y: "Width (mm)",
  z: "Depth (mm)",
};

// Sensible starting stone: a one-carat, well-cut, mid-grade diamond.
const START: Record<string, number | string> = {
  carat: 1.0, depth: 61.8, table: 57, x: 6.4, y: 6.4, z: 3.95,
  cut: "Ideal", color: "G", clarity: "VS2",
};

export function Predict() {
  const [row, setRow] = useState<Record<string, number | string>>(START);

  const result = useMemo(() => predict(model, row), [row]);
  const terms = useMemo(() => contributions(model, row, 6), [row]);

  const above = result.probability >= 0.5;
  const disagreement = Math.abs(result.linear - result.logTarget);

  return (
    <div className="stack">
      <div className="grid-2">
        <div>
          <p className="eyebrow">
            Describe a diamond
            <Tip
              label="these inputs"
              text="Every slider spans the range actually present in the training data, from its 0.1th to its 99.9th percentile. Push a value to the far end and you are asking the model about a diamond it has barely seen, which is where the two regressions start to disagree."
            />
          </p>
          {model.numeric.map((column) => {
            const range = model.ranges[column];
            return (
              <Slider
                key={column}
                label={NUMERIC_LABELS[column] ?? column}
                value={Number(row[column])}
                min={range.min}
                max={range.max}
                step={range.step}
                onChange={(value) => setRow((prev) => ({ ...prev, [column]: value }))}
                format={(value) => (column === "carat" ? value.toFixed(2) : value.toFixed(1))}
              />
            );
          })}
          {Object.entries(model.categorical).map(([column, spec]) => (
            <Choice
              key={column}
              label={column}
              value={String(row[column])}
              options={spec.categories}
              onChange={(value) => setRow((prev) => ({ ...prev, [column]: value }))}
              hint={`baseline: ${spec.dropped}`}
            />
          ))}
        </div>

        <div className="stack">
          <div className="card">
            <h3>
              Predicted price
              <Tip
                label="the two prices"
                text="Two models, same features. The plain least-squares fit predicts dollars directly. The log-target fit predicts log(price) and converts back, which handles the fact that error grows with price — it scores better overall, and it predicts the median rather than the mean."
              />
            </h3>
            <div style={{ display: "flex", gap: "2rem", flexWrap: "wrap", marginTop: "0.6rem" }}>
              <div>
                <div className="readout mono">{dollars(Math.max(result.linear, 0))}</div>
                <div className="sub">least squares on price</div>
              </div>
              <div>
                <div className="readout mono">{dollars(Math.max(result.logTarget, 0))}</div>
                <div className="sub">log-target model</div>
              </div>
            </div>
            {disagreement > 900 && (
              <p className="sub" style={{ marginTop: "0.85rem" }}>
                The two disagree by {dollars(disagreement)} here. Wide gaps mean you have
                described a diamond unlike anything in the training data — the models
                extrapolate differently once they leave it.
              </p>
            )}
          </div>

          <div className="card">
            <h3>
              Above the median price?
              <Tip
                label="the classifier"
                text={`The logistic model answers a different question: is this diamond worth more than ${dollars(headline.classification.threshold)}, the median price of the training rows? It returns a probability, and 0.5 is only the conventional place to cut it.`}
              />
            </h3>
            <div className="readout small mono" style={{ marginTop: "0.5rem" }}>
              <span className={above ? "good" : "muted"}>
                {above ? "above" : "below"} {dollars(headline.classification.threshold)}
              </span>
            </div>
            <div className="sub" style={{ marginTop: "0.25rem" }}>
              probability {probabilityLabel(result.probability)}
            </div>
            <div
              aria-hidden="true"
              style={{
                marginTop: "0.75rem", height: 6, borderRadius: 999,
                background: "var(--line)", overflow: "hidden",
              }}
            >
              <div
                style={{
                  width: `${Math.min(100, result.probability * 100)}%`,
                  height: "100%",
                  background: above ? "var(--good)" : "var(--muted)",
                }}
              />
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <h3>
          What moved this prediction
          <Tip
            label="contributions"
            text="Coefficient times feature value — what the model actually added up, not the coefficient alone. A large coefficient on a feature sitting exactly at its average contributes nothing to this particular price."
          />
        </h3>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Term</th>
                <th className="num">Contribution</th>
                <th>Direction</th>
              </tr>
            </thead>
            <tbody>
              {terms.map((term: { name: string; value: number }) => (
                <tr key={term.name}>
                  <td>{prettyFeature(term.name)}</td>
                  <td className="num">{dollars(term.value)}</td>
                  <td className={term.value >= 0 ? "good" : "bad"}>
                    {term.value >= 0 ? "pushes up" : "pulls down"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">
          <strong>This is the real model.</strong> The fitted coefficients, the training-set
          means and standard deviations, and the category vocabulary all travel with this
          page, and the arithmetic runs in your browser. Every build re-predicts 26 real
          diamonds here and compares the answers against scikit-learn&apos;s, so &ldquo;it
          matches the notebook&rdquo; is a test result rather than a claim.
        </p>
      </div>
    </div>
  );
}
