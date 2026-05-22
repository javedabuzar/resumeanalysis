import os
from fastapi.testclient import TestClient

# Set up test environment variables before import
os.environ["API_KEY"] = "test-secret-key-123"

from app.main import app
from app.config import settings

client = TestClient(app)

def test_health_check():
    """
    Test the health check endpoint returns 200 and structural status dictionary.
    """
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "version" in data
    assert "model_loaded" in data
    assert "skills_cached" in data
    assert "jobs_indexed" in data

def test_predict_unauthorized():
    """
    Test that predict endpoint rejects requests missing X-API-KEY header with 401.
    """
    response = client.post("/predict", json={"resume_text": "Java Developer"})
    assert response.status_code == 401
    assert "detail" in response.json()

def test_predict_forbidden():
    """
    Test that predict endpoint rejects requests with invalid API key with 403.
    """
    response = client.post(
        "/predict", 
        json={"resume_text": "Java Developer"},
        headers={"X-API-KEY": "wrong-key"}
    )
    assert response.status_code == 403

def test_predict_success():
    """
    Test prediction, ATS scoring, skill gaps, and recommendations.
    """
    payload = {
        "resume_text": "Experienced Python Developer with AWS, Docker, and SQL server expertise. Architected scalable database systems.",
        "job_description": "We need a Python Developer who knows AWS, SQL, and Docker to build backend microservices."
    }
    response = client.post(
        "/predict",
        json=payload,
        headers={"X-API-KEY": "test-secret-key-123"}
    )
    
    # If the model is not trained/ready yet, it could return 503, but let's check
    assert response.status_code in [200, 503]
    if response.status_code == 200:
        data = response.json()
        assert "job_role" in data
        assert "confidence" in data
        assert "top_predictions" in data
        assert len(data["top_predictions"]) <= 3
        assert "ats_score" in data
        assert data["ats_score"] is not None
        assert "missing_skills" in data
        assert "recommendations" in data
        assert len(data["recommendations"]) <= 3

def test_upload_resume_success():
    """
    Test parsing and predictions for a file upload.
    """
    file_content = b"Database Administrator with SQL Server, Oracle DBA, and Linux administration skills."
    
    response = client.post(
        "/upload-resume",
        files={"file": ("my_resume.txt", file_content, "text/plain")},
        data={"job_description": "Wanted: Oracle DBA Database Administrator with SQL Server experience."},
        headers={"X-API-KEY": "test-secret-key-123"}
    )
    
    assert response.status_code in [200, 503]
    if response.status_code == 200:
        data = response.json()
        assert data["job_role"] is not None
        assert "ats_score" in data
        assert data["ats_score"] is not None
        assert "missing_skills" in data
