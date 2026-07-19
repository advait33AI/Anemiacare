# AnemiaCare AI

Agentic anemia decision-support for food-fortification programmes, built on a real
diagnosed CBC dataset (1196 cleaned patients, 9 anemia types). Three areas:
Clinical (individual), Public Health (population + fortification scenario planning),
and Model & Validation. Decision-support only, not a diagnostic device.

## Files
- `AnemiaCare_AI_Colab.ipynb`  one-click launcher. Run all, click the link, use the app.
- `AnemiaCare_Validation.ipynb` transparent ML notebook: data, split, 7-model comparison,
  model-selection reasoning, confusion matrix, per-class F1, ROC-AUC, rule validation.
- `app.py` + `anemiacare/`  the Streamlit app and its Python package.
- `population_sample.csv`  300-patient sample (CBC + demographics) for the upload path.
- `requirements.txt`, `README.md`

## Run the app (Colab)
Open `AnemiaCare_AI_Colab.ipynb`, Runtime > Run all. Cell 3 auto-retries the tunnel and
prints a public link. Cell 4 is a LocalTunnel backup. Nothing to upload. Paste a free Groq
key in the app sidebar for AI explanations; ML, analytics, dashboards and validation work
without one.

## Problem it solves
Fortification programmes must decide which micronutrient to prioritise for a population
(iron vs folic acid), because different anemia types need different fortificants. The tool
types the anemia from a CBC, quantifies population burden with confidence intervals, flags
uncertain cases for human review, and estimates programme cost and impact, so a manager
decides which fortificant to prioritise, and where, with evidence. A human signs off before
any action.

## Model selection (the headline)
Seven classifiers were compared with 5-fold cross-validation. A single Decision Tree scored
highest (0.98), which reveals the labels are near rule-separable. But it outputs a probability
of 1.0 on every case, so it cannot support the confidence and human-review features. Random
Forest was chosen: 0.957 CV macro-F1, 0.999 ROC-AUC, and calibrated probabilities (47 distinct
levels) that the decision workflow depends on. The model was chosen to fit the workflow, not
the leaderboard.

## Architecture
Computation and language are separated: Python does every number, the LLM only explains.
Modules: engine, clinical, quality, statistics, population, simulation, economics,
visualization, reports, validation, agent (LangGraph + Groq). The clinical agent runs a
LangGraph pipeline (predict, morphology cross-check, route, interpret, optional reflect) with
a developer-mode trace of the graph, latency and tokens.

## Scientific honesty
- Anemia TYPE classification (9 classes), not circular binary detection.
- Cross-validated 0.957 macro-F1 is high partly because this dataset is clean and well
  separated; the confidence and review flags exist to surface where messy field data is
  less trustworthy.
- Scenario and economics figures are transparent PLANNING estimates; efficacy and cost
  defaults are illustrative and should be replaced with programme evidence.
- Leukemia and thrombocytopenia are routed to medical referral, never to fortification.
