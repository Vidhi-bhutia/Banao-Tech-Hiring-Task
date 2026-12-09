# Kestrel Home returns-risk demo

This local demo scores one order before dispatch, returns a relative risk score and employee-readable reasons, and provides a browser screen that calls the API. It uses no hosted model or paid API key.

## Run it

Requirements: Python 3.10+ and the supplied CSV files in this folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v test_app
python app.py
```

Open <http://127.0.0.1:8000/>. On startup the app runs a chronological validation, trains a final ranker on the labelled orders, and writes `predictions.csv`. Stop with Ctrl+C. To run only the validation, use `python app.py --evaluate-only`.

The service binds to localhost by default. Do not expose it to a network or upload the supplied customer/order data: the operations policy restricts data sharing.

## API

`POST /api/predict` accepts one JSON order, using the order fields documented in `README.txt` other than `returned`. The response contains `score` (0–1 relative risk ranking; not a calibrated probability), `score_type`, `recommended_action`, `reasons`, and `data_warnings`. `delivery_note`, service-event fields, pickup time, order ID, and source are not model features. Unknown customer/product references are called out in `data_warnings`.

Example:

```powershell
$order = @{
  order_id = "DEMO-ORDER"
  order_placed_at = "2026-09-10 11:30"
  customer_id = "DEMO-CUSTOMER"
  sku = "KH-AF-01"
  sales_channel = "web"
  payment_mode = "cod"
  discount_pct = 10
  qty = 1
  order_value_inr = 4679.10
  promised_delivery_days = 5
  delivery_pincode = "411001"
  is_gift = "N"
  customer_prior_orders = 3
  customer_prior_returns = 1
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/predict -ContentType "application/json" -Body $order
```

## Decisions and limits

- Train duplicates are partner-feed re-imports: one row per `order_id` is retained after checking duplicate outcomes agree.
- Pickup bookings and latest service events can occur after a return starts. They are excluded, along with raw delivery notes (which can contain access details), customer IDs, and the duplicate `source` marker.
- October 2025 order amounts are 100x inflated in the payment export. The price-to-list feature corrects that known anomaly.
- The holdout is the later quarter (April–June 2026), not a random split. The holdout cost scenario uses a probability calibration fitted on the immediately preceding complete quarter. That calibration did not transfer cleanly to the final refit, so shipped scores are for ranking only; the 11.18% break-even threshold is not a live action rule.
- The evidence does not meet the requested 95% accuracy bar. Accuracy is especially misleading here: predicting “not returned” for every order already gets about 88.5%. Use the score to prioritize a measured confirmation-call pilot, not to auto-hold dispatch.
- The Rs 45 call-review threshold uses the policy's 35% pilot prevention rate and Rs 1,150 return cost. A historical association or estimated saving is not a causal guarantee. Holding orders is not recommended; cancellation cost is not quantified.

See [evaluation-report.md](./evaluation-report.md), [memo-to-ritu.md](./memo-to-ritu.md), and [submission-form.md](./submission-form.md).
