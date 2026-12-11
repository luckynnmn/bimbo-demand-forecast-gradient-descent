# Forecast API and web page (P2)
 
Serves the frozen Gradient Descent linear regression (4 features). It needs only Python, FastAPI, Uvicorn and NumPy; no SQL Server and no training code. The same service also serves a web page for planners.
 
| File | What it is |
|---|---|
| `app.py` | The service: `/health`, `/predict`, `/predict_product`, and the web page at `/` |
| `static/index.html` | The web page (forecast, safety margin, cost of being wrong, what-if) |
| `artifacts/` | The saved model and history tables (13 MB) |
| `smoke_check_api.py` | Test that prints `PASS` when the service gives the reference forecast |
| `requirements-api.txt` | Packages the service needs |
| `build_artifacts.py` | Optional, author only: rebuilds `artifacts/` from the full training output |
 
## 1. Install (once)
 
```bash
cd api
pip install -r requirements-api.txt
```
 
## 2. Start the service (terminal 1)
 
```bash
cd api
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
 
Wait for `Application startup complete` and keep this terminal open. `Ctrl+C` stops the service.
 
## 3. Smoke check (terminal 2, standard library only)
 
```bash
cd api
python smoke_check_api.py
```
 
Expected first line: `PASS: health and forecast match the supplied reference.`
 
## 4. Web page
 
With the service running, open `http://127.0.0.1:8000` in a browser. The green line at the top ("Service ready") shows that the page is connected to the model. Do not open `index.html` by double-clicking it: the page needs the service.
 
- **One customer:** type a Customer ID, pick a product, and press *Get forecast*. The page shows the forecast, a suggested safety margin, and the cost of ordering too much or too little (the two unit costs are examples; type your own).
- **Whole product:** pick a week and a product. Week 9 shows actual demand against the forecast. Weeks 10 and 11 show the forecast of the test notebook next to the actual history of weeks 3 to 9; they have no actual in the data, so there is no gap.
- **What-if for the whole company:** drag a slider or type a number for yearly sales, the share of sales lost, and the share of the loss that remains. These are assumptions, not results of the model.
 
## 5. Call the API directly
 
```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"customer_id":1502792,"product_id":1242}'
curl -X POST http://127.0.0.1:8000/predict_product -H "Content-Type: application/json" -d '{"product_id":1242}'
```
 
On Windows PowerShell:
 
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body '{"customer_id": 1502792, "product_id": 1242}'
```
 
Interactive page with a button for every request: `http://127.0.0.1:8000/docs`.
 
| Request | Answer |
|---|---|
| `GET /health` | `{"status": "ready", "model_id": "..."}` |
| `POST /predict` | `predicted_units`, `predicted_log_demand`, the four feature values, and `known_customer`, `known_product`, `known_pair` |
| `POST /predict_product` | `customers_with_history`, `average_units_per_customer`, `total_units_all` (the total if every customer with history orders) |
 
Invalid input (for example a negative ID) returns status 422. A customer, product, or pair without history gets the average level instead of an error, and the response flags it.
 
## 6. If something goes wrong
 
| What you see | Cause and fix |
|---|---|
| `ConnectionRefusedError` or "Service not reachable" | The service is not running. Start it (step 2) and keep the terminal open. |
| `No module named uvicorn` or `fastapi` | Run `pip install -r requirements-api.txt`. |
| `Could not import module "app"` | You are not in the `api` folder. |
| Page shows `Internal Server Error` | `index.html` is not found. Put it in `api/static/index.html` (or in `api/`). |
| Page shows `{"detail":"Not Found"}` | The running service is an old version. Stop it and start it again. |
| Port 8000 is busy | Close the old terminal, or use `--port 8001` and open `http://127.0.0.1:8001`. |
 
## Artifacts (`artifacts/`)
 
- `model.npz`: weights, intercept, standardization means and standard deviations, feature names
- `history_compact.npz`: lookup tables for the 4 features
- `model_metadata.json`: model_id and the reference example used by the smoke check
 
## Rebuild (optional; needs the 203 MB `history_stats_final.pkl`, which is not in GitHub)
 
```bash
python build_artifacts.py <project_folder> <outputs_final_folder>
```
 