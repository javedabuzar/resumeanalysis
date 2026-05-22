# Use official lightweight Python image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_KEY=dev-secret-key-123

# Set working directory
WORKDIR /app

# Install system dependencies for document parser and packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source and config files
COPY app/ app/
COPY src/ src/
COPY dataset/job_postings_index.csv dataset/job_postings_index.csv
COPY dataset/dataset2/06_skills.csv dataset/dataset2/06_skills.csv

# Copy trained model files (model.pkl, vectorizer.pkl, skills_set.pkl)
COPY models/ models/

# Expose the API server port
EXPOSE 8000

# Run FastAPI app with Gunicorn process manager and Uvicorn workers for production performance
CMD ["gunicorn", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "app.main:app", "--bind", "0.0.0.0:8000", "--timeout", "120"]
