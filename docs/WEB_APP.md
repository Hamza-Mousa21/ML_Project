# Booking Insight — interactive ML system

React/Vite frontend + FastAPI backend. This application consumes the existing project data, shared preprocessing and evaluation functions, and notebook results; it does not overwrite model artifacts or modify the official split.

## Windows local setup

From the repository root, in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r back_end/requirements-web.txt
.\.venv\Scripts\python.exe -m uvicorn back_end.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd front_end
npm install
npm run dev
```

Open the Vite URL, usually http://localhost:5173. API docs: http://127.0.0.1:8000/docs. Vite proxies /api to port 8000; CORS is unnecessary in this setup.

To run the production build locally: run npm run build in front_end, then restart FastAPI and open http://127.0.0.1:8000.

## Workflow

1. Select official data or upload a labeled **engineered hotel CSV** with exactly 21 inputs plus is_canceled.
2. Explore only training data. Uploads use their own stratified 80/20 split (seed 42), exact full-row deduplication and training-only imputers inside the pipeline. Official data uses the existing split and common.py. Raw or generic CSVs are not supported.
3. Load available notebook results or run a fixed experiment. Seven models: Dummy, Logistic Regression, Naive Bayes, Decision Tree, Random Forest, XGBoost and calibrated linear SVM. The dummy is a reference, not tuned; all other app experiments use a fixed GridSearchCV, five stratified folds, F1 refit, and one held-out evaluation after fitting. Runtime experiments are deliberately distinct from notebooks; their parameter grids are demo-sized and not claims of globally optimal tuning.
4. Compare only engineered results within the same source; incomplete or different-variant results are marked. Notebook results may have incomplete tuning documentation. For the archived official test, prior exposure means experiments are not fresh independent estimates. No test-driven tuning is performed.
5. See confusion matrix, metrics, real ROC curve, and training-set permutation importance (descriptive, not causal). A missing ROC curve can be reconstructed from a compatible saved pipeline only if the archived F1 agrees.
6. Use a saved model to predict; form validates all 21 fields. The response is model class and class-1 probability; it is not a guaranteed or necessarily calibrated risk for every algorithm.

New app models and JSON are saved under back_end/runtime, excluded from Git. Official app runs persist across local restarts for the same CSV fingerprints. Uploaded data is held in process memory and must be uploaded again after a restart; its artifacts remain on disk but are not loaded into a different session. Existing notebook joblib/JSONs are unchanged. Models without compatible saved artifacts must be trained, not fabricated. Uploaded files cannot be used to supply executable model objects.

## Deployment

Docker build using the optional Dockerfile.booking:

```powershell
docker build -f Dockerfile.booking -t booking-insight .
docker run --rm -p 8000:8000 booking-insight
```

A container host such as Render can use Dockerfile.booking and the platform PORT environment variable. Use **one worker**: job status and uploads are in memory. Set up persistent disk for runtime if needed. The container has not been deployed; a hosted link and demo must be completed by the team. This is a course demo, not a production multi-user SaaS: upload/job limits are bounded per process but authentication, per-user isolation for public use, rate limiting, job recovery, and long-term artifact retention are not implemented. Limit access to your team/instructor while testing. The course handout lists Flask/Django/Streamlit, while this implementation uses the team's requested FastAPI; confirm framework acceptance with the instructor.

## Team responsibilities

Review the model catalog mappings against newly merged artifacts, especially SVM. The application cannot certify results that have not been saved by the team. Preserve the official data and model results; do not retrain from the test set or tune from test metrics. Verify the deployment, screenshots/video, report and slides separately.
