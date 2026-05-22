from pydantic import BaseModel, Field
from typing import List, Optional

class PredictRequest(BaseModel):
    resume_text: str = Field(
        ..., 
        description="The raw text of the resume to be analyzed.",
        examples=["Experienced Python Developer with 5 years in AWS and Docker."]
    )
    job_description: Optional[str] = Field(
        None, 
        description="Optional job description text to compute ATS score and perform skill gap analysis.",
        examples=["Looking for a Software Engineer with skills in Python, Docker, AWS and SQL."]
    )

class JobRecommendation(BaseModel):
    job_id: int = Field(..., description="LinkedIn Job ID")
    title: str = Field(..., description="Job Title")
    company: str = Field(..., description="Company Name")
    location: str = Field(..., description="Job Location")
    match_score: int = Field(..., description="Similarity match score out of 100")

class PredictResponse(BaseModel):
    job_role: str = Field(..., description="Predicted Job category/role")
    confidence: float = Field(..., description="Model confidence score for the prediction")
    top_predictions: List[str] = Field(..., description="Top 3 predicted job categories")
    top_confidences: List[float] = Field(..., description="Confidence scores of the top 3 categories")
    ats_score: Optional[int] = Field(None, description="ATS match score (0-100) against job description, if provided")
    missing_skills: List[str] = Field(default=[], description="Skills required by the job description but missing from the resume")
    matched_skills: List[str] = Field(default=[], description="Skills shared by both the resume and the job description")
    resume_skills: List[str] = Field(default=[], description="All professional skills extracted from the resume")
    suggestions: List[str] = Field(default=[], description="AI resume improvement suggestions")
    recommendations: List[JobRecommendation] = Field(default=[], description="Top matched job recommendations from LinkedIn postings")

class HealthResponse(BaseModel):
    status: str = Field(..., description="API Status")
    version: str = Field(..., description="API Version")
    model_loaded: bool = Field(..., description="Is the ML model loaded in memory")
    skills_cached: bool = Field(..., description="Are the parsing skills loaded in memory")
    jobs_indexed: bool = Field(..., description="Is the job recommendation index loaded in memory")
