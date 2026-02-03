# Web Interface Test Plan

## Test 1: Backend API

### Start Backend
```bash
cd web/backend
python server.py
```

Expected: Server starts on http://localhost:8000

### Test Endpoints

1. **Health Check**
   ```bash
   curl http://localhost:8000/api/health
   ```
   Expected: `{"status": "healthy"}`

2. **List Datasets**
   ```bash
   curl http://localhost:8000/api/datasets
   ```
   Expected: List of CSV files from `data/raw/`

3. **Run Experiment**
   ```bash
   curl -X POST http://localhost:8000/api/run-experiment \
     -H "Content-Type: application/json" \
     -d '{"dataset": "sample_dataset.csv", "models": ["lr", "rf"]}'
   ```
   Expected: `{"experiment_id": "exp_...", "status": "running"}`

4. **Check Status**
   ```bash
   curl http://localhost:8000/api/status/{experiment_id}
   ```
   Expected: Status object with experiment details

5. **Get Results**
   ```bash
   curl http://localhost:8000/api/results/{experiment_id}
   ```
   Expected: Results with metrics when completed

## Test 2: Frontend

### Start Frontend
```bash
cd web/frontend
npm run dev
```

Expected: Dev server on http://localhost:5173

### Manual Testing

1. **Home Page**
   - [ ] Hero section displays
   - [ ] Features cards show
   - [ ] Recent experiments load (if any)
   - [ ] Navigation works

2. **Run Experiment Page**
   - [ ] Dataset dropdown populated
   - [ ] Can select multiple models
   - [ ] Form validation works
   - [ ] Submit button creates experiment
   - [ ] Redirects to results page

3. **Results Page**
   - [ ] Status badge shows correct state
   - [ ] Auto-polls for updates while running
   - [ ] Metrics table displays when complete
   - [ ] Chart renders correctly
   - [ ] Best model card shows
   - [ ] Download buttons work

## Test 3: End-to-End

1. Open frontend (http://localhost:5173)
2. Click "Run New Experiment"
3. Select `sample_dataset.csv`
4. Select `lr` and `rf`
5. Click "Run Experiment"
6. Wait for completion (watch status updates)
7. Verify metrics match CLI output
8. Download CSV file
9. Compare with `experiments/web_results/{exp_id}/summary.csv`

## Success Criteria

✅ All API endpoints respond correctly
✅ Frontend loads without errors
✅ Can create and track experiments
✅ Results display accurately
✅ Downloads work
✅ Results match CLI exactly
