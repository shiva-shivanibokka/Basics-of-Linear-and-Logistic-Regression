// One entry per panel. Kept apart from the components so the rail, the panel
// header and the "?" tooltip all read from the same description and cannot
// drift into saying different things about the same tab.

export type Panel = {
  id: string;
  title: string;
  badge: string;
  tagline: string;
  help: string;
};

export const PANELS: Panel[] = [
  {
    id: "predict",
    title: "Price a diamond",
    badge: "live model",
    tagline:
      "Both models, running in your browser. No server, no API — the fitted coefficients travel with the page and the arithmetic happens here.",
    help: "A fitted linear model is a dot product; a logistic model is a dot product behind a sigmoid. Exporting the scaler statistics and coefficients is enough to reproduce scikit-learn exactly, which CI verifies against 26 real diamonds on every build.",
  },
  {
    id: "data",
    title: "Twenty impossible diamonds",
    badge: "data check",
    tagline:
      "Twenty rows claim a length, width or depth of exactly zero. Finding them was worth more than every modelling decision on this page combined.",
    help: "A diamond cannot measure 0 mm. Those zeros are missing measurements written as numbers. Marking them missing lets the pipeline's imputer fill them from the training median — and cuts the better model's error by 19%.",
  },
  {
    id: "leakage",
    title: "What leakage actually costs",
    badge: "measured",
    tagline:
      "Three leaks, priced on this dataset instead of asserted. The result is not the one the textbooks imply, and it is the reason discipline has to be structural.",
    help: "Leakage is letting information from the test rows reach the model. The interesting question is not whether it is bad but how much it moves the score — because if it moves the score by nothing, you cannot detect it by looking at the score.",
  },
  {
    id: "fit",
    title: "Fit and residuals",
    badge: "regression",
    tagline:
      "Predicted against actual, and what is left over. The residual plot is what motivated the log-target model — it fans out, and that fan is a fixable shape.",
    help: "A residual is actual minus predicted. Scattered evenly around zero means the model has extracted what it can. A widening cone means the error grows with the price, which a log transform straightens out.",
  },
  {
    id: "threshold",
    title: "Moving the threshold",
    badge: "classification",
    tagline:
      "The model outputs a probability. Turning it into a yes or no is a separate decision, and it is yours — drag it and watch precision trade against recall.",
    help: "0.5 is a default, not a result. Every point on the ROC curve is one choice of cutoff. Which one is right depends on whether a false positive or a false negative costs you more.",
  },
  {
    id: "coefficients",
    title: "What drives the price",
    badge: "interpretation",
    tagline:
      "The chart every tutorial ends on, with the two caveats that make it honest — one about units, one about collinearity.",
    help: "Numeric coefficients are per one standard deviation; one-hot coefficients are versus that column's dropped baseline category. They are not the same unit, and near-collinear predictors make individual coefficients unstable in sign.",
  },
  {
    id: "about",
    title: "About",
    badge: "how and why",
    tagline: "What this is, how it was built, and what it does not claim.",
    help: "Every number on this page is computed by the same code the notebooks run, checked against them on every build.",
  },
];
