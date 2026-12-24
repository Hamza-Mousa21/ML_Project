# StaySense AI — Hotel booking and cancellation intelligence

Local academic demo: React/Vite customer experience, FastAPI, and the team's existing ML notebooks and saved artifacts.

## Start on Windows (PowerShell)

In the extracted project root, use Python 3.14 (the environment used for the saved models).

Terminal 1:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r back_end/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn back_end.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (from the same root):
```powershell
cd front_end
npm.cmd install
npm.cmd run dev
```

Open the Local URL Vite prints (usually http://localhost:5173).
API documentation: http://127.0.0.1:8000/docs.

## Accounts

Register a new customer account from the website. For a local staff demo:

| Role | Email | Password |
|---|---|---|
| Administrator | admin@staysense.example | StaySenseDemo!2026 |
| Hotel partner | partner@staysense.example | StaySenseDemo!2026 |

The demo password can be overridden by setting STAYSENSE_DEMO_PASSWORD before first startup. Existing SQLite accounts are not reset automatically. Demo accounts must not be exposed on a public server.

## Implemented workflows

- Customer: search and filter the demonstration hotel catalogue, hotel details, favorites, compare hotels, account, simulated checkout, own booking history, change dates, cancel subject to the displayed policy, FAQ.
- Partner: assigned-property reservation inbox and availability calendar; illustrative occupancy and booking value.
- Administrator: bookings, cancellation prediction, historical analytics, model comparison, high-risk queue, logged follow-up actions, audit history, what-if risk changes, risk-weighted booking value, capacity scenario planner.
- ML lab: official dataset exploration and schema, engineered CSV upload/validation, stratified 80/20 split for uploads, five-fold stratified training CV, F1-based refit, metrics (accuracy, precision, recall, F1, F2 and ROC AUC), confusion matrix, ROC curve, model comparison, feature importance and prediction. Results from original notebooks and new fixed app experiments are kept separate.

## Reproducibility and limitations

The bundled official dataset has 69,916 train and 17,480 test rows; there are 21 engineered predictors. Official data is read locally. The saved train/test fingerprints match the team's source, and preprocessing is fitted in training folds for new experiments. The official test split has already been viewed by the team: reproducing it is not a fresh independent evaluation. Do not select parameters using test scores. Saved historical results can use different tuning protocols. F2 is secondary. XGBoost class-weighted is the booking risk model, selected because its recorded CV F1 (0.67147) is the highest of the selected team configurations as of December 24, 2026. This is not a claim that it wins every metric. The default is frozen for this release; new team scores should be reviewed before a change. Models without matching saved artifacts are marked unavailable for saved prediction. The lab exposes distinct SVM Linear and SVM RBF entries. Their saved estimators use decision margins, not probabilities. Fixed experiments are separate from archived team results.

The hotel catalogue and prices, payment, availability, taxes and actions are demonstration data. No real card data, payments, emails, calls or messages are processed. Wishlist is browser-local per account. Risk scores are uncalibrated estimates; risk-weighted booking value is a scenario, not an accounting loss estimate. Capacity planning is advisory only, not automated overbooking. Partner access is limited to a demo property. Actual inventory integration, public deployment security, maps of real hotels, complete property editing, real refunds, external notifications and reviews are outside this version. Images may require internet access.

The original team notebooks and model artifacts remain separate from application experiments. The integration installer uses the current repository artifacts, including the latest Decision Tree. No notebooks, datasets, evaluation JSON or saved pipelines are copied into the checkout.

## Verification

Use `python -m back_end.verify_artifacts` for read-only model/schema checks. Add `--full` to reproduce archived test metrics with the existing fitted model (may take time for RBF SVM). This is not training or a new independent test. Models with no published artifact remain results-only. Saved scikit-learn artifacts with a version mismatch are rejected for inference; ask their authors to regenerate with the pinned version and original training procedure. The retrieved Linear SVM artifact reported 1.10.0, whereas the shared environment pins 1.9.1. Verify other newly published artifacts locally before deployment.

```powershell
.\.venv\Scripts\python.exe -m pip install pytest httpx
.\.venv\Scripts\python.exe -m pytest -q tests/test_staysense_web.py
cd front_end
npm.cmd run build
```

Keep back_end/storage private and untracked. This is a local academic demo, not production-ready authentication or payment infrastructure.

## Integrate into existing repository

The installation script copies only application source and documentation to an existing checkout, preserving notebook, dataset and model files. Run the installation script with an explicit repository destination, review its reported file changes, and test before committing.
