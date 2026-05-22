import logging
import os
from fastapi import FastAPI, File, UploadFile, Form, Depends, HTTPException, status
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from typing import Optional
import time

# Import configurations and auth
from app.config import settings
from app.auth import verify_api_key
from app.schemas import PredictRequest, PredictResponse, HealthResponse, JobRecommendation

# Import ML, NLP and parsing modules
from src.preprocessing import clean_text
from src.parser import extract_text
from src.prediction import get_prediction_engine, PredictionEngine
from src.ats_scorer import calculate_ats_score, analyze_skill_gap, generate_suggestions, load_skills_set, extract_skills
from src.recommender import recommend_jobs, load_job_index

# Configure Logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Cache for frequent predictions (dictionary mapping hash of resume+jd to PredictResponse dictionary)
_prediction_cache = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan handler to load ML models and search indexes once at startup.
    This prevents slow inference on the first user request.
    """
    logger.info("Initializing SaaS API services...")
    
    # 1. Warm up skills set
    try:
        load_skills_set()
        logger.info("Skills database loaded.")
    except Exception as e:
        logger.error(f"Failed to load skills database: {e}")
        
    # 2. Warm up job index
    try:
        load_job_index()
        logger.info("Job postings recommendation index loaded.")
    except Exception as e:
        logger.error(f"Failed to load job postings recommendation index: {e}")
        
    # 3. Warm up ML model
    try:
        get_prediction_engine()
        logger.info("ML model and TF-IDF vectorizer loaded into memory.")
    except Exception as e:
        logger.error(f"ML model loading failed. Make sure model training was completed. Error: {e}")
        
    yield
    logger.info("Shutting down API services...")
    _prediction_cache.clear()

# Initialize FastAPI App
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.API_VERSION,
    description="Production-ready SaaS API for AI Resume Screening, Job Category Prediction, ATS Matching and Career Recommendations.",
    lifespan=lifespan
)

# Enable CORS for frontend clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, lock this down to specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    logger.info(f"Method: {request.method} | Path: {request.url.path} | Status: {response.status_code} | Duration: {duration:.4f}s")
    return response

@app.get("/", response_class=HTMLResponse)
def read_root():
    """
    Serves the modern, dynamic single-page dashboard UI.
    """
    index_path = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return """
    <html>
        <head><title>AI Resume SaaS</title></head>
        <body style="font-family: sans-serif; background: #0b0a15; color: white; display: flex; align-items: center; justify-content: center; height: 100vh; margin: 0;">
            <div style="text-align: center;">
                <h1>AI Resume SaaS API is Running</h1>
                <p>Interactive docs: <a href="/docs" style="color: #6366f1;">/docs</a></p>
                <p style="color: #64748b;">index.html not found. Please create app/index.html to display the UI.</p>
            </div>
        </body>
    </html>
    """

@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_api_key)])
def predict(request: PredictRequest):
    """
    Predicts the candidate's job category based on resume text and calculates ATS metrics 
    if a job description is provided.
    
    Requires 'X-API-KEY' header authentication.
    """
    resume_text = request.resume_text
    jd_text = request.job_description or ""
    
    # Check cache to optimize response times
    cache_key = hash((resume_text, jd_text))
    if cache_key in _prediction_cache:
        logger.info("Serving prediction from cache...")
        return _prediction_cache[cache_key]
        
    # ML inference
    try:
        engine = get_prediction_engine()
        ml_result = engine.predict(resume_text)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Machine Learning model is not available: {str(e)}"
        )
        
    # Calculate ATS Match and Skill Gap if Job Description is provided
    ats_score = None
    missing_skills = []
    matched_skills = []
    suggestions = []
    
    if jd_text.strip():
        ats_score = calculate_ats_score(resume_text, jd_text)
        gap_results = analyze_skill_gap(resume_text, jd_text)
        missing_skills = gap_results["missing_skills"]
        matched_skills = gap_results["matched_skills"]
        suggestions = generate_suggestions(resume_text, missing_skills)
    else:
        # Generate basic layout suggestions even without a job description
        suggestions = generate_suggestions(resume_text, [])
        
    # Job Recommendations
    recommendations_raw = recommend_jobs(resume_text, top_n=3)
    recommendations = [JobRecommendation(**item) for item in recommendations_raw]
    
    # Extract all resume skills
    res_skills = sorted(list(extract_skills(resume_text)))
    
    response_data = PredictResponse(
        job_role=ml_result["job_role"],
        confidence=ml_result["confidence"],
        top_predictions=ml_result["top_predictions"],
        top_confidences=ml_result["top_confidences"],
        ats_score=ats_score,
        missing_skills=missing_skills,
        matched_skills=matched_skills,
        resume_skills=res_skills,
        suggestions=suggestions,
        recommendations=recommendations
    )
    
    # Store in cache
    _prediction_cache[cache_key] = response_data
    return response_data

@app.post("/upload-resume", response_model=PredictResponse, dependencies=[Depends(verify_api_key)])
async def upload_resume(
    file: UploadFile = File(..., description="PDF, DOCX, or TXT resume file"),
    job_description: Optional[str] = Form(None, description="Optional job description text to match against")
):
    """
    Parses an uploaded resume file (PDF, DOCX, or TXT), extracts text automatically,
    predicts the job category, and calculates ATS matching metrics.
    
    Requires 'X-API-KEY' header authentication.
    """
    contents = await file.read()
    filename = file.filename
    
    # Parse resume text from bytes
    try:
        resume_text = extract_text(contents, filename)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error parsing uploaded file {filename}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while parsing the file: {str(e)}"
        )
        
    if not resume_text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded resume contains no readable text."
        )
        
    # Reuse predict logic
    predict_req = PredictRequest(resume_text=resume_text, job_description=job_description)
    return predict(predict_req)

@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    API Health status endpoint.
    Checks model loading and indices availability.
    """
    model_loaded = False
    try:
        get_prediction_engine()
        model_loaded = True
    except Exception:
        pass
        
    skills_cached = False
    try:
        skills_cached = len(load_skills_set()) > 0
    except Exception:
        pass
        
    jobs_indexed = False
    try:
        jobs_indexed = len(load_job_index()) > 0
    except Exception:
        pass
        
    status_str = "healthy" if model_loaded else "degraded"
    
    return HealthResponse(
        status=status_str,
        version=settings.API_VERSION,
        model_loaded=model_loaded,
        skills_cached=skills_cached,
        jobs_indexed=jobs_indexed
    )
