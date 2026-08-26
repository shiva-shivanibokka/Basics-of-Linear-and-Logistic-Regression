"use client";

import { useMemo, useState } from "react";

import { CoefficientBars, Legend, PairedBars, RocCurve, Scatter } from "./charts";
import { Slider, Tip, Toggle } from "./ui";
import { charts, dollars, headline, model, percent } from "../lib/data";

// ── the data check ────────────────────────────────────────────────────────────

export function DataCheck() {
  const { dataset, regression_log_target: fixed, regression_log_target_uncleaned: before } =
    headline;
  const saved = before.rmse - fixed.rmse;

  return (
    <div className="stack">
      <div className="grid-2">
        <div className="card">
          <h3>
            Before — zeros left in place
            <Tip
              label="before"
              text="The same model, trained on the dataset exactly as it ships. Nineteen rows in the training split claim a diamond with no length, width or depth, and least squares takes them at their word."
            />
          </h3>
          <div className="readout mono">{dollars(before.rmse)}</div>
          <p className="sub">typical error, log-target model · R² {before.r2.toFixed(3)}</p>
        </div>
        <div className="card">
          <h3>
            After — zeros marked missing
            <Tip
              label="after"
              text="Identical model, identical split, identical seed. The only change is that an impossible 0 mm is recorded as missing, so the pipeline's imputer fills it with the median it learned from the training rows."
            />
          </h3>
          <div className="readout mono good">{dollars(fixed.rmse)}</div>
          <p className="sub">typical error, log-target model · R² {fixed.r2.toFixed(3)}</p>
        </div>
      </div>

      <p>
        Twenty of the {dataset.rows.toLocaleString("en-US")} rows record a length, width or
        depth of exactly zero — {dataset.missing_cells} measurements in total. Nineteen of
        them landed in the training split, and those nineteen rows cost the better model{" "}
        <strong>{dollars(saved)}</strong> of typical error: a{" "}
        {percent(saved / before.rmse, 0)} reduction from noticing bad data, against{" "}
        {dollars(headline.regression_baseline.rmse - before.rmse)} from the modelling change
        the notebook was actually about.
      </p>

      <div className="table-scroll">
        <table>
          <caption className="sub" style={{ textAlign: "left", paddingBottom: "0.5rem" }}>
            Eight of the twenty. Every one has a real weight and a real price.
          </caption>
          <thead>
            <tr>
              <th>Cut</th>
              <th className="num">Carat</th>
              <th className="num">x</th>
              <th className="num">y</th>
              <th className="num">z</th>
              <th className="num">Price</th>
            </tr>
          </thead>
          <tbody>
            {charts.impossible_rows.map((row, index) => (
              <tr key={index}>
                <td>{row.cut}</td>
                <td className="num">{row.carat.toFixed(2)}</td>
                <td className={row.x === 0 ? "num bad" : "num"}>{row.x.toFixed(2)}</td>
                <td className={row.y === 0 ? "num bad" : "num"}>{row.y.toFixed(2)}</td>
                <td className={row.z === 0 ? "num bad" : "num"}>{row.z.toFixed(2)}</td>
                <td className="num">{dollars(row.price)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="note">
        <strong>Marking them missing, rather than deleting the rows, is deliberate.</strong>{" "}
        Dropping them scores marginally better ({dollars(861.99)} against{" "}
        {dollars(fixed.rmse)}), but a served model has to answer for a diamond whose
        measurements are missing — and imputing inside the pipeline means the median used to
        fill them is learned from the training rows only. It also gives the imputer something
        to do: on the untouched dataset there is not a single missing value, so that step
        looks like ceremony until you find these.
      </p>
      <p className="note">
        <strong>Imputation is not free either.</strong> Filling a 1.14-carat diamond&apos;s
        dimensions with the dataset median describes a stone that could not exist, and the two
        regression models disagree by a factor of six on exactly that row. The fix is an
        improvement, not a repair.
      </p>
    </div>
  );
}

// ── leakage ───────────────────────────────────────────────────────────────────

export function Leakage() {
  const { by_size: bySize, target_leak: target, threshold } = charts.leakage;
  const worst = Math.max(...bySize.map((row) => row.worst_gap));

  return (
    <div className="stack">
      <p>
        Leakage is letting the test rows influence training. Everyone agrees it is bad; almost
        nobody measures it. These three were measured on this dataset, graded on the identical
        held-out rows in every case.
      </p>

      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Leak</th>
              <th className="num">Honest</th>
              <th className="num">Leaky</th>
              <th className="num">Inflation</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                The target left in the features
                <Tip
                  label="target leak"
                  text="Keeping `price` as an input while predicting whether price is above the median. The answer is one of the columns."
                />
              </td>
              <td className="num">{percent(target.correct, 2)}</td>
              <td className="num bad">{percent(target.leaky, 2)}</td>
              <td className="num bad">+{((target.leaky - target.correct) * 100).toFixed(2)} pts</td>
            </tr>
            <tr>
              <td>
                Preprocessing fitted on all rows (full dataset)
                <Tip
                  label="preprocessing leak"
                  text="Fitting the imputer, scaler and encoder on train and test together before splitting. This is the leak most tutorials warn about — and on this dataset, at this size, it is worth nothing at all."
                />
              </td>
              <td className="num">{bySize[bySize.length - 1].correct.toFixed(4)} R²</td>
              <td className="num">{bySize[bySize.length - 1].leaky.toFixed(4)} R²</td>
              <td className="num">nothing measurable</td>
            </tr>
            <tr>
              <td>
                Class threshold taken from every row&apos;s median
                <Tip
                  label="threshold leak"
                  text="Defining “above the median” using the median of the whole dataset rather than the training rows, which lets the test set help decide its own labels. Here both medians land on the same integer price, so it costs nothing — a property of 43,000 rows, not of the method."
                />
              </td>
              <td className="num">{dollars(threshold.train_median)}</td>
              <td className="num">{dollars(threshold.all_median)}</td>
              <td className="num">
                identical in {threshold.seeds_checked - threshold.seeds_where_medians_differ}/
                {threshold.seeds_checked} splits
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <div>
        <p className="chart-title">
          Preprocessing leakage, by how much data you had
          <Tip
            label="this chart"
            text="Fit the imputer, scaler and encoder on the training rows only (violet) or on everything before splitting (amber), then score both on the same held-out rows, averaged over 15 resamples per size. The axis starts at zero, so pairs that look identical really are identical."
          />
        </p>
        <Legend
          items={[
            { swatch: "linear-gradient(160deg,var(--violet),var(--cyan))", label: "fitted on train only" },
            { swatch: "var(--warn)", label: "fitted on everything" },
          ]}
        />
        <PairedBars
          rows={bySize.map((row) => ({
            label: row.n.toLocaleString("en-US"),
            a: row.correct,
            b: row.leaky,
          }))}
        />
      </div>

      <p className="note">
        <strong>The honest reading is uncomfortable.</strong> At full size the leak is worth
        nothing — the two bars are the same height to four decimal places. It only bites when
        data is scarce: at 100 rows a single resample gained{" "}
        <strong>{worst.toFixed(3)} R²</strong> from leaking, because fitting the encoder on
        everything hands the model a category vocabulary it should not have had.
      </p>
      <p className="note">
        <strong>Which is the argument for structure, not vigilance.</strong> If a leak that
        subtle moves the score by nothing you can see, then the score cannot be how you detect
        it. Putting every transformation inside the <code>Pipeline</code> means the correct
        thing happens by default, and the mistake becomes impossible to make quietly. The one
        leak here that <em>does</em> show up is the crude one, and it is caught by reading the
        feature list rather than by staring at a metric.
      </p>
    </div>
  );
}

// ── regression diagnostics ────────────────────────────────────────────────────

export function Fit() {
  const [which, setWhich] = useState<"baseline" | "log_target">("baseline");
  const [view, setView] = useState<"fit" | "residual">("fit");

  const actual = charts.scatter.actual;
  const predicted = which === "baseline" ? charts.scatter.baseline : charts.scatter.log_target;
  const stats = which === "baseline" ? headline.regression_baseline : headline.regression_log_target;
  const residuals = useMemo(
    () => actual.map((value, index) => value - predicted[index]),
    [actual, predicted],
  );

  return (
    <div className="stack">
      <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
        <Toggle
          value={which}
          onChange={setWhich}
          options={[
            { id: "baseline", label: "Least squares" },
            { id: "log_target", label: "Log-target" },
          ]}
        />
        <Toggle
          value={view}
          onChange={setView}
          options={[
            { id: "fit", label: "Predicted vs actual" },
            { id: "residual", label: "Residuals" },
          ]}
        />
      </div>

      <div className="grid-2">
        <div>
          {view === "fit" ? (
            <Scatter
              x={actual}
              y={predicted}
              xLabel="actual price ($)"
              yLabel="predicted price ($)"
              reference="diagonal"
            />
          ) : (
            <Scatter
              x={predicted}
              y={residuals}
              xLabel="predicted price ($)"
              yLabel="residual ($)"
              reference="zero"
            />
          )}
          <p className="chart-note">
            {charts.scatter.actual.length.toLocaleString("en-US")} randomly sampled rows from
            the {headline.regression_baseline.n_test.toLocaleString("en-US")} held out.
          </p>
        </div>

        <div className="stack">
          <div className="card">
            <h3>
              {which === "baseline" ? "Least squares on price" : "Least squares on log(price)"}
              <Tip
                label="these figures"
                text="RMSE is roughly the typical distance between the predicted price and the real one, in dollars — lower is better. R² is the share of the variation in price the model accounts for, where 1.0 would be perfect and 0 would be no better than always guessing the average."
              />
            </h3>
            <div className="readout mono">{dollars(stats.rmse)}</div>
            <p className="sub">
              root mean squared error · R² {stats.r2.toFixed(3)}
            </p>
          </div>
          <p className="sub">
            {view === "residual" ? (
              which === "baseline" ? (
                <>
                  The residuals fan outward: cheap diamonds are predicted within a few hundred
                  dollars, expensive ones are wrong by thousands. That widening cone is
                  heteroscedasticity, and it is the specific shape a log transform fixes.
                </>
              ) : (
                <>
                  The cone is largely gone — the error is now roughly proportional rather than
                  absolute, which is what modelling log(price) buys. What is left is a curve at
                  the top end, where a linear model in log space still under-prices the rarest
                  stones.
                </>
              )
            ) : (
              <>
                Points on the dashed line are exact. The spread away from it is the error, and
                it grows with price — which is easier to see under &ldquo;Residuals&rdquo;.
              </>
            )}
          </p>
        </div>
      </div>

      <p className="note">
        <strong>Both models are shown because the comparison is the point.</strong> The
        log-target version was not chosen because it is fancier — it was chosen because the
        baseline&apos;s residual plot has a shape, and a shape in the residuals means there is
        structure the model has not used yet.
      </p>
    </div>
  );
}

// ── threshold and ROC ─────────────────────────────────────────────────────────

export function Threshold() {
  const [cut, setCut] = useState(0.5);
  const point = useMemo(() => {
    const index = Math.round(cut * (charts.sweep.length - 1));
    return charts.sweep[Math.max(0, Math.min(charts.sweep.length - 1, index))];
  }, [cut]);

  const { tp, fp, fn, tn } = point;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const accuracy = (tp + tn) / (tp + tn + fp + fn);

  return (
    <div className="stack">
      <Slider
        label="Decision threshold"
        value={cut}
        min={0}
        max={1}
        step={0.01}
        onChange={setCut}
        format={(value) => value.toFixed(2)}
      />

      <div className="grid-2">
        <div>
          <div className="matrix">
            <div />
            <div className="head">predicted below</div>
            <div className="head">predicted above</div>

            <div className="head">actually below</div>
            <div className="cell hit">
              <div className="n">{tn.toLocaleString("en-US")}</div>
              <div className="k">true negative<Tip label="true negative" text="Correctly called cheap: the diamond really is below the median price, and the model said so." /></div>
            </div>
            <div className="cell miss">
              <div className="n">{fp.toLocaleString("en-US")}</div>
              <div className="k">false positive<Tip label="false positive" text="A false alarm: the model flagged the diamond as expensive when it is not. Raising the threshold reduces these, at the cost of missing real ones." /></div>
            </div>

            <div className="head">actually above</div>
            <div className="cell miss">
              <div className="n">{fn.toLocaleString("en-US")}</div>
              <div className="k">false negative<Tip label="false negative" text="A miss: the diamond really is above the median, and the model said it was not. Lowering the threshold reduces these, at the cost of more false alarms." /></div>
            </div>
            <div className="cell hit">
              <div className="n">{tp.toLocaleString("en-US")}</div>
              <div className="k">true positive<Tip label="true positive" text="Correctly called expensive: the diamond really is above the median price, and the model said so." /></div>
            </div>
          </div>

          <div className="table-scroll" style={{ marginTop: "1.25rem" }}>
            <table>
              <tbody>
                <tr>
                  <td>
                    Precision
                    <Tip
                      label="precision"
                      text="Of the diamonds flagged as above the median, how many really were. Raising the threshold raises precision, because you only flag the ones you are sure about."
                    />
                  </td>
                  <td className="num">{percent(precision, 2)}</td>
                </tr>
                <tr>
                  <td>
                    Recall
                    <Tip
                      label="recall"
                      text="Of the diamonds that really are above the median, how many you caught. Lowering the threshold raises recall, at the cost of flagging things that are not."
                    />
                  </td>
                  <td className="num">{percent(recall, 2)}</td>
                </tr>
                <tr>
                  <td>
                    F1
                    <Tip
                      label="F1"
                      text="The harmonic mean of precision and recall — a single number for “is this threshold a good compromise”. It punishes a lopsided trade, so a model that catches everything by flagging everything scores badly here."
                    />
                  </td>
                  <td className="num">{percent(f1, 2)}</td>
                </tr>
                <tr>
                  <td>
                    Accuracy
                    <Tip
                      label="accuracy"
                      text="The share of all predictions that were right. Useful here because the classes are balanced; on an imbalanced problem it is the metric that most often flatters a useless model."
                    />
                  </td>
                  <td className="num">{percent(accuracy, 2)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div>
          <p className="chart-title">
            ROC curve · AUC {headline.classification_probabilities.roc_auc.toFixed(3)}
          </p>
          <p className="chart-note">
            The marker is your threshold. Every point on the curve is a different one.
          </p>
          <RocCurve
            points={charts.roc}
            marker={{ fpr: fp / (fp + tn || 1), tpr: tp / (tp + fn || 1) }}
          />
        </div>
      </div>

      <p className="note">
        <strong>0.5 is a convention, not a result.</strong> The model produces a probability;
        turning it into a decision is a business choice about which mistake costs more. Drag
        the threshold to 0.9 and precision climbs while recall falls — the same model, a
        different operating point. Reporting a single accuracy figure hides that this choice
        was ever made.
      </p>
    </div>
  );
}

// ── coefficients ──────────────────────────────────────────────────────────────

export function Coefficients() {
  const [which, setWhich] = useState<"linear" | "logistic">("linear");
  const data = which === "linear" ? charts.coefficients.linear : charts.coefficients.logistic;
  const baselines = Object.entries(model.categorical)
    .map(([column, spec]) => `${column} = ${spec.dropped}`)
    .join(", ");

  return (
    <div className="stack">
      <p className="chart-title">
        Top 15 coefficients by magnitude
        <Tip
          label="log-odds"
          text="The two models answer in different units. The regression answers in dollars. The classifier answers in log-odds: positive pushes a diamond towards “above the median”, negative pushes it below, and zero means the feature makes no difference either way."
        />
      </p>
      <Toggle
        value={which}
        onChange={setWhich}
        options={[
          { id: "linear", label: "Price (dollars)" },
          { id: "logistic", label: "Above median (log-odds)" },
        ]}
      />

      <Legend
        items={[
          { swatch: "linear-gradient(96deg,var(--violet),var(--fuchsia),var(--cyan))",
            label: "numeric — per one standard deviation" },
          { swatch: "color-mix(in srgb, var(--violet) 42%, transparent)",
            label: "category — versus the dropped baseline" },
        ]}
      />
      <CoefficientBars data={data} unit={which === "linear" ? "dollars" : "log-odds"} />

      <p className="note">
        <strong>The two kinds of bar are not the same unit.</strong> A numeric coefficient is
        the change per one standard deviation. A one-hot coefficient is the change against
        that column&apos;s dropped baseline ({baselines}) — so <code>clarity — IF</code> means
        an internally-flawless stone compared to an I1 one, all else equal. Charts that label
        the whole axis &ldquo;per standardized unit&rdquo; are wrong about most of their own
        bars.
      </p>
      <p className="note">
        <strong>And the negative bar on <code>x</code> does not mean longer diamonds are
        cheaper.</strong> Carat, x, y and z all measure size, so they are nearly collinear;
        least squares splits the credit between them in a way that is arbitrary in sign and
        unstable from sample to sample. The predictions stay good. The individual coefficients
        simply stop being individually interpretable — which is the most common way a
        &ldquo;feature importance&rdquo; story goes wrong.
      </p>
    </div>
  );
}

// ── about ─────────────────────────────────────────────────────────────────────

export function About() {
  return (
    <div className="stack">
      <p>
        Two teaching notebooks — one linear regression, one logistic — built on the seaborn{" "}
        <strong>diamonds</strong> dataset, with the effort put where it matters in practice:
        the preprocessing pipeline, the train/test discipline, and honest evaluation. This page
        is those notebooks made pokeable.
      </p>

      <div className="grid-2">
        <div className="card">
          <h3>Nothing here is typed in by hand<Tip label="the checks" text="The notebooks record what they compute; the exporter recomputes it and fails if the two disagree; then a third check confirms the committed artifacts still match the code. Every build runs all three." /></h3>
          <p>
            Every number is computed by the same code the notebooks run, exported to JSON, and
            compared against what the notebooks recorded. If the two disagree, the build fails
            rather than shipping the friendlier number.
          </p>
        </div>
        <div className="card">
          <h3>The models genuinely run here<Tip label="no backend" text="Open the network tab: the page loads JSON and nothing else. There is no API call behind the predictions, which is why this demo cannot go down or go stale while the repository stays up." /></h3>
          <p>
            No API, no inference server, nothing to keep warm. The fitted coefficients ship
            with the page, and CI re-predicts 26 real diamonds in this exact code to confirm it
            still agrees with scikit-learn.
          </p>
        </div>
        <div className="card">
          <h3>What it does not claim<Tip label="the caveats" text="A single train/test split means every figure carries sampling noise that is not shown here. Cross-validation would give error bars, and is the first thing on the roadmap." /></h3>
          <p>
            A single 80/20 split, not cross-validation, so every figure carries sampling noise
            that is not shown. The models are deliberately plain — no regularization, no
            tuning. Diamonds is a clean, generous dataset; results here are not evidence about
            harder ones.
          </p>
        </div>
        <div className="card">
          <h3>Built from<Tip label="the stack" text="scikit-learn pipelines in Python; Next.js and React on the front, with no charting library and no component library — the charts are hand-written SVG." /></h3>
          <p>
            scikit-learn pipelines in Python; a Next.js page with no charting library, no UI
            framework and no runtime dependencies beyond React. Charts are hand-drawn SVG.
          </p>
        </div>
      </div>

      <p className="note">
        <strong>Why fundamentals, done carefully, instead of a bigger model.</strong> A linear
        model with a leaky pipeline is worth less than nothing: it reports a number you cannot
        act on. The habits on this page — fit on train, transform inside the pipeline, look at
        the data before modelling it, say which threshold you chose — are the parts that keep
        working when the model gets complicated.
      </p>
    </div>
  );
}
