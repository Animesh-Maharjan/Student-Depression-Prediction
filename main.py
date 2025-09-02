from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Union
import pandas as pd
import mlflow
import mlflow.sklearn
from datetime import datetime
import os
import traceback
import redis

# === App Initialization ===
app = FastAPI(
    title="Depression Prediction API",
    description="API for depression prediction model management and inference",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global exception handlers
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request, exc):
    log_message(f"HTTP error: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail},
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    error_messages = []
    for error in exc.errors():
        error_messages.append({
            "loc": error["loc"],
            "msg": error["msg"],
            "type": error["type"]
        })
    log_message(f"Validation error: {error_messages}")
    return JSONResponse(
        status_code=422,
        content={"detail": error_messages},
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    error_msg = f"Unhandled exception: {str(exc)}"
    log_message(error_msg)
    log_message(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "type": type(exc).__name__
        },
    )

# === Service Configuration ===
# Create directories if they don't exist
os.makedirs(os.path.join(os.path.dirname(__file__), "assignment", "static"), exist_ok=True)
os.makedirs(os.path.join(os.path.dirname(__file__), "assignment", "templates"), exist_ok=True)

# Setup static files
static_dir = os.path.join(os.path.dirname(__file__), "assignment", "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Templates
templates_dir = os.path.join(os.path.dirname(__file__), "assignment", "templates")
templates = Jinja2Templates(directory=templates_dir)

# Redis connection
redis_conn = redis.Redis(host="127.0.0.1", port=6379)

# MLflow config
MLFLOW_TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME = "depression_prediction"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Model cache
model_cache = {
    "model": None,
    "run_id": None,
    "loaded_at": None
}

# === Input/Output Models ===
class DepressionData(BaseModel):
    Gender: str = Field(..., description="Gender (Male/Female/Other)")
    Age: float = Field(..., ge=0, description="Age in years")
    City: str = Field(..., description="City of residence")
    Profession: str = Field(..., description="Profession (e.g., Student)")
    Academic_Pressure: float = Field(..., ge=0, le=10, description="Academic pressure score (0-10)")
    Work_Pressure: float = Field(..., ge=0, le=10, description="Work pressure score (0-10)")
    CGPA: float = Field(..., ge=0, le=10, description="Cumulative Grade Point Average")
    Study_Satisfaction: float = Field(..., ge=0, le=10, description="Study satisfaction score (0-10)")
    Job_Satisfaction: float = Field(..., ge=0, le=10, description="Job satisfaction score (0-10)")
    Sleep_Duration: str = Field(..., description="Sleep duration (e.g., 5-6 hours)")
    Dietary_Habits: str = Field(..., description="Dietary habits (e.g., Healthy, Moderate)")
    Degree: str = Field(..., description="Degree (e.g., B.Pharm, BSc)")
    Have_you_ever_had_suicidal_thoughts: str = Field(..., description="Suicidal thoughts (Yes/No)")
    Work_Study_Hours: float = Field(..., ge=0, description="Work/study hours per day")
    Financial_Stress: float = Field(..., ge=0, le=10, description="Financial stress score (0-10)")
    Family_History_of_Mental_Illness: str = Field(..., description="Family history (Yes/No)")

    class Config:
        schema_extra = {
            "example": {
                "Gender": "Male",
                "Age": 22.0,
                "City": "Visakhapatnam",
                "Profession": "Student",
                "Academic_Pressure": 7.0,
                "Work_Pressure": 5.0,
                "CGPA": 8.5,
                "Study_Satisfaction": 6.0,
                "Job_Satisfaction": 5.0,
                "Sleep_Duration": "5-6 hours",
                "Dietary_Habits": "Healthy",
                "Degree": "B.Pharm",
                "Have_you_ever_had_suicidal_thoughts": "No",
                "Work_Study_Hours": 8.0,
                "Financial_Stress": 6.0,
                "Family_History_of_Mental_Illness": "No"
            }
        }

class PredictionResponse(BaseModel):
    depression_probability: float
    depression_prediction: int
    model_run_id: str
    prediction_time: str

# === Utility Functions ===
def log_message(message):
    """Log a message with timestamp"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{timestamp}] {message}")

def get_latest_model():
    """Load the latest model from MLflow or cache"""
    try:
        redis_run_id = redis_conn.get('depression:model_run_id')
        if redis_run_id:
            redis_run_id = redis_run_id.decode('utf-8')
    except Exception as e:
        log_message(f"Warning: Could not get run ID from Redis: {e}")
        redis_run_id = None

    if not redis_run_id:
        try:
            experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
            if not experiment:
                raise HTTPException(status_code=500, 
                               detail=f"Experiment '{EXPERIMENT_NAME}' not found in MLflow")
            runs = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                order_by=["start_time DESC"],
                max_results=1
            )
            if runs.empty:
                raise HTTPException(status_code=500, detail="No runs found in the experiment")
            redis_run_id = runs.iloc[0].run_id
        except Exception as e:
            log_message(f"Error getting latest run from MLflow: {e}")
            raise HTTPException(status_code=500, 
                               detail=f"Error getting latest run from MLflow: {str(e)}")

    if model_cache["model"] is not None and model_cache["run_id"] == redis_run_id:
        log_message(f"Using cached model (Run ID: {redis_run_id})")
        return model_cache["model"], redis_run_id

    try:
        log_message(f"Loading model from MLflow (Run ID: {redis_run_id})")
        model = mlflow.sklearn.load_model(f"runs:/{redis_run_id}/model")
        model_cache["model"] = model
        model_cache["run_id"] = redis_run_id
        model_cache["loaded_at"] = datetime.now()
        log_message(f"Model loaded successfully from MLflow")
        return model, redis_run_id
    except Exception as e:
        log_message(f"Error loading model from MLflow: {e}")
        raise HTTPException(status_code=500, 
                           detail=f"Error loading model from MLflow: {str(e)}")

# === Startup and Shutdown Events ===
@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    log_message("Starting Depression Prediction API")
    try:
        # Verify Redis connection
        redis_conn.ping()
        log_message("Redis connection successful")
    except Exception as e:
        log_message(f"Warning: Redis connection failed: {str(e)}")
    
    try:
        # Verify MLflow connection
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment:
            log_message(f"Connected to MLflow experiment: {EXPERIMENT_NAME}")
        else:
            log_message(f"Warning: MLflow experiment {EXPERIMENT_NAME} not found")
    except Exception as e:
        log_message(f"Warning: MLflow connection failed: {str(e)}")
    
    log_message("API startup complete")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup resources on shutdown"""
    log_message("Shutting down Depression Prediction API")
    # Clean up resources if needed
    model_cache["model"] = None
    log_message("API shutdown complete")

# === Routes ===
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page"""
    return templates.TemplateResponse("index.html", {"request": request, "title": "Depression Prediction API"})

@app.post("/predict", response_model=PredictionResponse)
async def predict(data: DepressionData):
    """Make a depression prediction for a single record with enhanced error handling"""
    try:
        # Get the model
        try:
            model, run_id = get_latest_model()
        except Exception as e:
            log_message(f"Error loading model: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Error loading model: {str(e)}")
        
        # Convert input data to DataFrame
        try:
            input_df = pd.DataFrame([data.dict()])
            
            # Rename columns if needed to match training data format
            column_mapping = {
                "Academic_Pressure": "Academic Pressure",
                "Work_Pressure": "Work Pressure",
                "Study_Satisfaction": "Study Satisfaction",
                "Job_Satisfaction": "Job Satisfaction",
                "Have_you_ever_had_suicidal_thoughts": "Have you ever had suicidal thoughts ?",
                "Work_Study_Hours": "Work/Study Hours",
                "Financial_Stress": "Financial Stress",
                "Family_History_of_Mental_Illness": "Family History of Mental Illness",
                "Sleep_Duration": "Sleep Duration",
                "Dietary_Habits": "Dietary Habits"
            }
            
            input_df = input_df.rename(columns=column_mapping)
            log_message(f"Model input columns: {input_df.columns.tolist()}")
        except Exception as e:
            log_message(f"Error preparing input data: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Error preparing input data: {str(e)}")
        
        # Make prediction
        try:
            prediction_proba = model.predict_proba(input_df)[:, 1][0]
            prediction_class = int(prediction_proba >= 0.5)
        except Exception as e:
            log_message(f"Error during model prediction: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Error during model prediction: {str(e)}")
        
        return PredictionResponse(
            depression_probability=float(prediction_proba),
            depression_prediction=prediction_class,
            model_run_id=run_id,
            prediction_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
    except HTTPException:
        # Re-raise HTTP exceptions to preserve their status codes
        raise
    except Exception as e:
        log_message(f"Unexpected error during prediction: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    import sys
    
    try:
        log_message("Starting Depression Prediction API")
        # Start the server
        uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
    except Exception as e:
        log_message(f"Fatal error during API startup: {str(e)}")
        traceback.print_exc()
        sys.exit(1)