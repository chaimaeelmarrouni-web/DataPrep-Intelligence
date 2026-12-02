"""Main FastAPI application entrypoint for DataPrep Studio."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import os

from app.api.routes_datasets import router as datasets_router
from app.api.routes_profiling import router as profiling_router
from app.api.routes_recommendations import router as recommendations_router
from app.api.routes_cleaning import router as cleaning_router
from app.api.routes_transform import router as transform_router
from app.api.routes_ml_prep import router as ml_prep_router
from app.api.routes_history import router as history_router
from app.api.routes_export import router as export_router
from app.api.routes_balancing import router as balancing_router
from app.api.routes_learning_paradigm import router as paradigm_router
from app.api.routes_feature_selection import router as feature_selection_router
from app.api.routes_intelligence import router as intelligence_router
from app.api.routes_advanced_analysis import router as analysis_router
from app.api.routes_encoding import router as encoding_router

app = FastAPI(
    title="DataPrep Intelligence API",
    description="Professional Full-Stack Data Profiling, Cleaning, Transformation and ML Preparation Platform",
    version="2.0.0",
)

# Enable CORS for React frontend (Vite runs on port 5173 / 3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include all routers
API_PREFIX = "/api/v1"
app.include_router(datasets_router, prefix=API_PREFIX)
app.include_router(profiling_router, prefix=API_PREFIX)
app.include_router(recommendations_router, prefix=API_PREFIX)
app.include_router(cleaning_router, prefix=API_PREFIX)
app.include_router(transform_router, prefix=API_PREFIX)
app.include_router(ml_prep_router, prefix=API_PREFIX)
app.include_router(history_router, prefix=API_PREFIX)
app.include_router(export_router, prefix=API_PREFIX)
app.include_router(balancing_router, prefix=API_PREFIX)
app.include_router(paradigm_router, prefix=API_PREFIX)
app.include_router(feature_selection_router, prefix=API_PREFIX)
app.include_router(intelligence_router, prefix=API_PREFIX)
app.include_router(analysis_router, prefix=API_PREFIX)
app.include_router(encoding_router, prefix=API_PREFIX)

@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "app": "DataPrep Intelligence", "version": "2.0.0"}

# Check if frontend production dist directory exists to serve static files
FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
