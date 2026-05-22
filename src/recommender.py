import pandas as pd
import numpy as np
import os
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing import clean_text

logger = logging.getLogger(__name__)

JOB_INDEX_PATH = "dataset/job_postings_index.csv"
_job_index_df = None

def load_job_index():
    """
    Caches and loads the job index dataframe from disk.
    """
    global _job_index_df
    if _job_index_df is not None:
        return _job_index_df
        
    if os.path.exists(JOB_INDEX_PATH):
        try:
            _job_index_df = pd.read_csv(JOB_INDEX_PATH)
            logger.info(f"Loaded {len(_job_index_df)} job postings for recommendations.")
            return _job_index_df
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
    df_jobs = load_job_index()
    if df_jobs is None or len(df_jobs) == 0:
        logger.warning("No job index available for recommendations.")
        return []
        
    cleaned_resume = clean_text(resume_text)
    if not cleaned_resume:
        return []
        
    try:
        # Filter out empty descriptions
        df_jobs_valid = df_jobs.dropna(subset=['description']).copy()
        descriptions = df_jobs_valid['description'].astype(str).tolist()
        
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
            row = df_jobs_valid.iloc[idx]
            match_score = int(round(float(similarities[idx]) * 100))
            # Bound match score between 0 and 100
            match_score = max(0, min(100, match_score))
            
            recommendations.append({
                "job_id": int(row['job_id']) if pd.notna(row['job_id']) else 0,
                "title": str(row['title']),
                "company": str(row['company_name']) if pd.notna(row['company_name']) else "Confidential",
                "location": str(row['location']) if pd.notna(row['location']) else "Remote",
                "match_score": match_score
            })
            
        return recommendations
    except Exception as e:
        logger.error(f"Error in recommendation engine: {e}")
        return []
