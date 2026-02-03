# AI Bug Predictor - Web Interface

Modern web interface for running defect prediction experiments and visualizing results.

## Quick Start

### Backend (Terminal 1)

```bash
cd web/backend
python server.py
```

API will be available at: http://localhost:8000
API Docs: http://localhost:8000/docs

### Frontend (Terminal 2)

```bash
cd web/frontend
npm install  # First time only
npm run dev
```

Frontend will be available at: http://localhost:5173

## Features

- ✅ **Dataset Selection**: Browse and select from available datasets
- ✅ **Model Configuration**: Choose multiple ML models (LR, RF, SVM, MLP)
- ✅ **Background Execution**: Experiments run asynchronously
- ✅ **Live Status**: Auto-updating status while experiment runs
- ✅ **Results Visualization**: Tables and charts for metrics
- ✅ **Best Model Highlight**: Automatically identifies top performer
- ✅ **File Downloads**: Export results as CSV, JSON, or text reports

## Architecture

```
web/
├── backend/                   # FastAPI server
│   ├── api.py                # REST API endpoints
│   ├── server.py             # Uvicorn entry point
│   └── experiment_manager.py # Experiment lifecycle
│
└── frontend/                  # React application
    ├── src/
    │   ├── api/              # API client
    │   ├── components/       # Reusable components
    │   ├── pages/            # Page components
    │   └── styles/           # CSS
    └── package.json
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/datasets` | List available datasets |
| POST | `/api/run-experiment` | Start new experiment |
| GET | `/api/status/{id}` | Get experiment status |
| GET | `/api/results/{id}` | Get experiment results |
| GET | `/api/download/{id}/{type}` | Download result files |
| GET | `/api/experiments` | List recent experiments |

## Screenshots

### Home Page
- Hero section with project description
- Recent experiments list
- Feature highlights

### Run Experiment
- Dataset dropdown
- Model selection checkboxes
- Run button with loading state

### Results Dashboard
- Status indicator
- Best model card
- Metrics table
- Performance comparison chart
- Download buttons

## Development

### Install Dependencies

**Backend**:
```bash
pip install fastapi uvicorn python-multipart
```

**Frontend**:
```bash
cd web/frontend
npm install
```

### Run Development Servers

Both servers support hot reload for development.

## Tech Stack

- **Backend**: FastAPI 0.104+, Python 3.8+
- **Frontend**: React 18, Vite 5
- **Charts**: Recharts
- **Routing**: React Router DOM

## Notes

- Results are stored in `experiments/web_results/`
- Frontend polls for status updates every 3 seconds
- CORS is configured for localhost:5173 and localhost:3000
- No ML code is modified - backend wraps existing experiment runner

## Troubleshooting

**Backend not starting?**
- Check Python dependencies: `pip install -r ../../requirements.txt`
- Make sure port 8000 is not in use

**Frontend not connecting?**
- Ensure backend is running on port 8000
- Check browser console for CORS errors
- Verify API_BASE_URL in `src/api/client.js`

**No datasets shown?**
- Add CSV files to `data/raw/` directory
- Generate sample data: `python generate_sample_data.py`
