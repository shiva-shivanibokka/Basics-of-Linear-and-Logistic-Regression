"use client";

import { useState } from "react";

import { Predict } from "./components/Predict";
import { About, Coefficients, DataCheck, Fit, Leakage, Threshold } from "./components/panels";
import { Facets, Tip } from "./components/ui";
import { PANELS } from "./tabs";
import { dollars, headline, percent } from "./lib/data";

const BODIES: Record<string, () => React.JSX.Element> = {
  predict: Predict,
  data: DataCheck,
  leakage: Leakage,
  fit: Fit,
  threshold: Threshold,
  coefficients: Coefficients,
  about: About,
};

export default function Page() {
  const [active, setActive] = useState(PANELS[0].id);
  const panel = PANELS.find((p) => p.id === active) ?? PANELS[0];
  const Body = BODIES[panel.id];

  return (
    <main className="shell">
      <header className="masthead">
        <div>
          <p className="eyebrow">Linear &amp; logistic regression · fundamentals</p>
          <h1>The unglamorous parts, done properly</h1>
          <p className="lede">
            Two notebooks that predict a diamond&apos;s price and whether it sits above the
            median — built with leakage-free scikit-learn pipelines, and turned into something
            you can poke at. Both fitted models run in this page.
          </p>
        </div>
        <Facets />
      </header>

      <dl className="strip">
        <div>
          <dt>
            Diamonds
            <Tip
              label="the dataset"
              text="The diamonds dataset that ships with seaborn: 53,940 stones, each with a weight, three physical measurements, three quality grades, and the price it sold for. Nothing is downloaded or configured — it arrives with the library."
            />
          </dt>
          <dd className="mono">{headline.dataset.rows.toLocaleString("en-US")}</dd>
        </div>
        <div>
          <dt>
            Held out for testing
            <Tip
              label="held out"
              text="20% of the rows, chosen once with a fixed seed and never shown to the model during training. Every score on this page is measured on these rows only — a model's accuracy on data it has already seen tells you nothing."
            />
          </dt>
          <dd className="mono">{headline.dataset.test_rows.toLocaleString("en-US")}</dd>
        </div>
        <div>
          <dt>
            Price error
            <Tip
              label="price error"
              text="Root mean squared error of the log-target regression on the held-out rows — roughly, the typical distance between the predicted price and the real one."
            />
          </dt>
          <dd className="mono">{dollars(headline.regression_log_target.rmse)}</dd>
        </div>
        <div>
          <dt>
            Above/below accuracy
            <Tip
              label="accuracy"
              text="How often the logistic model correctly calls a diamond above or below the median price. It reads high partly because the task is genuinely easy — price is largely determined by carat and clarity — and partly because the two classes are balanced by construction."
            />
          </dt>
          <dd className="mono">{percent(headline.classification.accuracy, 1)}</dd>
        </div>
        <div>
          <dt>
            Bad rows found
            <Tip
              label="bad rows"
              text="Diamonds recording a length, width or depth of exactly zero. Finding them mattered more than any modelling decision here."
            />
          </dt>
          <dd className="mono">{headline.dataset.impossible_rows}</dd>
        </div>
      </dl>

      <div className="board">
        <nav className="rail" role="tablist" aria-label="Panels">
          {PANELS.map((entry) => (
            <button
              key={entry.id}
              role="tab"
              type="button"
              aria-selected={entry.id === active}
              aria-controls="panel-body"
              onClick={() => setActive(entry.id)}
            >
              {entry.title}
            </button>
          ))}
        </nav>

        <section className="panel" id="panel-body" role="tabpanel" aria-label={panel.title}>
          <header>
            <span className="chip">{panel.badge}</span>
            <h2>
              {panel.title}
              <Tip label={panel.title} text={panel.help} />
            </h2>
            <p className="tagline">{panel.tagline}</p>
          </header>
          <Body />
        </section>
      </div>

      <footer className="colophon">
        <span>Built by Shivani Bokka</span>
        <span>
          <a href="https://github.com/shiva-shivanibokka/Basics-of-Linear-and-Logistic-Regression">
            Source and notebooks on GitHub
          </a>
        </span>
      </footer>
    </main>
  );
}
