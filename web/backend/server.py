"""
Server Entry Point for AI Bug Predictor Web API.

Starts the FastAPI server using Uvicorn.

Author: AI Bug Predictor Research Team
"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )
