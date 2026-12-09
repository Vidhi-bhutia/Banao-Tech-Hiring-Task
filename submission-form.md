# Submission form — Kestrel Home Returns Risk

## Expected score and rationale

The brief does not specify the official scoring metric. Before scoring the unlabelled orders, I expect approximately **0.79 ROC-AUC** or **0.41 average precision** if evaluated like the April–June chronological holdout. This estimate is grounded in a 2,126-order future-quarter holdout and is not a guarantee. The final scores are for ranking, not calibrated probabilities. I do **not** expect 95% accuracy: the model achieved 89.5%, while an all-negative guess already gets 88.5%.

## Deliverable

- `predictions.csv`: 2,096 rows; `order_id,score`; scores are relative risk rankings (not calibrated probabilities), higher means more likely.
- Working local screen and `POST /api/predict` endpoint: `app.py` and `index.html`.
- Setup and usage: `README.md`.
- Evidence and decision: `evaluation-report.md` and `memo-to-ritu.md`.

## Decision

Use the score to rank a small, measured confirmation-call pilot. Do not automatically hold dispatch. The 11.18% call threshold follows the stated Rs 45 call cost, 35% historical prevention rate, and Rs 1,150 return cost; cancellation cost for holds is unknown.

## AI and cost disclosure

- Used the Copilot coding assistant in VS Code to inspect the supplied data/policy, write and test the local model, API, interface, and documents.
- No paid model API, external inference service, or customer-data upload was used. No incremental API charge was incurred; any Copilot subscription cost is not visible here and is not estimated.
- Python, pandas, and scikit-learn run locally. No per-order model/API cost.

## Tried, changed, and discarded

- Compared later orders to earlier orders rather than randomly splitting time.
- Removed duplicate partner-feed imports, post-return service/pickup fields, raw delivery notes, customer IDs, and the source marker from model features.
- Corrected the documented 100x October payment export anomaly in the price feature.
- Discarded the 95% accuracy claim as an unsupported success criterion; retained scores as ranking/probability estimates with explicit caveats.

## Important limitation

July–September outcomes are not available. The backtest is one temporal quarter, and estimated call savings assume the historical pilot effect transfers; they are not observed or causal savings.
