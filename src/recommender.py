import csv
import numpy as np
import os
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing import clean_text

logger = logging.getLogger(__name__)

JOB_INDEX_PATH = "dataset/job_postings_index.csv"
_job_index = None  # list of dicts

def load_job_index():
    """
    Caches and loads the job index from disk as a list of dicts.
    Replaces pandas with built-in csv to reduce Lambda bundle size by ~50 MB.
    """
    global _job_index
    if _job_index is not None:
        return _job_index

    if os.path.exists(JOB_INDEX_PATH):
        try:
            rows = []
            with open(JOB_INDEX_PATH, newline='', encoding='utf-8', errors='replace') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append(row)
            _job_index = rows
            logger.info(f"Loaded {len(_job_index)} job postings for recommendations.")
            return _job_index
        except Exception as e:
            logger.error(f"Error loading job index CSV from {JOB_INDEX_PATH}: {e}")
    else:
        logger.warning(f"Job index CSV not found at {JOB_INDEX_PATH}.")

    return None


def recommend_jobs(resume_text: str, top_n: int = 3) -> list:
    """
    Matches candidate resume against job postings using TF-IDF cosine similarity.
    Returns the top_n recommended jobs.
    """
    jobs = load_job_index()
    if not jobs:
        logger.warning("No job index available for recommendations.")
        return []

    cleaned_resume = clean_text(resume_text)
    if not cleaned_resume:
        return []

    try:
        # Filter out rows with empty descriptions
        valid_jobs = [r for r in jobs if r.get('description', '').strip()]
        if not valid_jobs:
            return []

        descriptions = [str(r['description']) for r in valid_jobs]

        # Fit vectorizer on job descriptions and transform resume
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
        jobs_tfidf = vectorizer.fit_transform(descriptions)
        resume_tfidf = vectorizer.transform([cleaned_resume])

        # Compute similarities
        similarities = cosine_similarity(resume_tfidf, jobs_tfidf).flatten()

        # Get top indices
        top_indices = np.argsort(similarities)[::-1][:top_n]

        recommendations = []
        for idx in top_indices:
            row = valid_jobs[idx]
            match_score = int(round(float(similarities[idx]) * 100))
            match_score = max(0, min(100, match_score))

            # Safe field extraction (replaces pd.notna)
            job_id_raw = row.get('job_id', '')
            company = row.get('company_name', '').strip() or 'Confidential'
            location = row.get('location', '').strip() or 'Remote'
            try:
                job_id = int(job_id_raw) if job_id_raw.strip() else 0
            except (ValueError, AttributeError):
                job_id = 0

            recommendations.append({
                "job_id": job_id,
                "title": str(row.get('title', 'Unknown')),
                "company": company,
                "location": location,
                "match_score": match_score
            })

        return recommendations
    except Exception as e:
        logger.error(f"Error in recommendation engine: {e}")
        return []
