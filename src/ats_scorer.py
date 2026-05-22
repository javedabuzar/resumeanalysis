import re
import os
import pickle
import logging
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing import clean_text

# Stop words and generic English/Resume words that are NOT skills
STOP_WORDS = {
    'to', 'in', 'it', 'and', 'the', 'for', 'with', 'on', 'at', 'by', 'an', 'be', 'as', 'is', 'of', 'from',
    'this', 'that', 'with', 'about', 'can', 'will', 'should', 'would', 'have', 'has', 'had', 'do', 'does',
    'did', 'but', 'or', 'so', 'if', 'we', 'you', 'i', 'he', 'she', 'they', 'our', 'my', 'their', 'your',
    'me', 'him', 'her', 'them', 'us', 'its', 'who', 'whom', 'which', 'what', 'whose', 'why', 'how', 'where',
    'when', 'there', 'here', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
    'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just',
    'don', 'should', 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', 'couldn', 'didn', 'doesn',
    'hadn', 'hasn', 'haven', 'isn', 'ma', 'mightn', 'mustn', 'needn', 'shan', 'shouldn', 'wasn', 'weren',
    'won', 'wouldn',
    # Common highly generic verbs and terms in resumes that are NOT actual technical/hard skills
    'experience', 'years', 'year', 'month', 'months', 'strong', 'good', 'great', 'excellent', 'highly',
    'build', 'design', 'develop', 'test', 'write', 'manage', 'lead', 'run', 'create', 'support', 'work',
    'team', 'client', 'project', 'projects', 'professional', 'responsibilities', 'responsible', 'ability',
    'skills', 'knowledge', 'understanding', 'working', 'using', 'used', 'use', 'various', 'multiple',
    'successfully', 'performed', 'provided', 'assisted', 'helped', 'involved', 'participated', 'duties',
    'required', 'needs', 'needed', 'want', 'wanted', 'seeking', 'look', 'looking', 'join', 'opportunity'
}

logger = logging.getLogger(__name__)

# Path to cached skills set
SKILLS_SET_PATH = "models/skills_set.pkl"
RAW_SKILLS_CSV = "dataset/dataset2/06_skills.csv"

_skills_set = None

def load_skills_set() -> set:
    """
    Loads the set of skills from cache, or builds it from raw CSV with strict filtering.
    Uses case-insensitive/lowercase strings for fast matching.
    """
    global _skills_set
    if _skills_set is not None:
        return _skills_set
        
    if os.path.exists(SKILLS_SET_PATH):
        try:
            with open(SKILLS_SET_PATH, "rb") as f:
                _skills_set = pickle.load(f)
            logger.info(f"Loaded {len(_skills_set)} skills from cache.")
            return _skills_set
        except Exception as e:
            logger.warning(f"Error loading cached skills set, rebuilding: {e}")
            
    # Rebuild from raw CSV
    if os.path.exists(RAW_SKILLS_CSV):
        try:
            logger.info("Building skills set from raw CSV...")
            df = pd.read_csv(RAW_SKILLS_CSV)
            skills = df['skill'].dropna().astype(str).str.strip().str.lower().unique()
            
            valid_skills = set()
            for s in skills:
                # 1. Skip if empty
                if not s:
                    continue
                # 2. Skip if it is a stop word or generic resume term
                if s in STOP_WORDS:
                    continue
                # 3. Skip if it has more than 3 words (too long, likely a sentence)
                if len(s.split()) > 3:
                    continue
                # 4. Filter out very short skill names (less than 2 chars, unless common like C or R)
                if len(s) >= 2 or s in ['c', 'r', 'go']:
                    valid_skills.add(s)
            
            # Save cache
            os.makedirs(os.path.dirname(SKILLS_SET_PATH), exist_ok=True)
            with open(SKILLS_SET_PATH, "wb") as f:
                pickle.dump(valid_skills, f)
            _skills_set = valid_skills
            logger.info(f"Built skills set with {len(_skills_set)} items.")
            return _skills_set
        except Exception as e:
            logger.error(f"Error building skills set from CSV: {e}")
            
    # Fallback default skills list if no file exists
    logger.warning("No skills file found. Using default skill fallback.")
    fallback = {"python", "java", "sql", "aws", "docker", "kubernetes", "c++", "c#", ".net", 
                "javascript", "react", "node.js", "c", "r", "go", "project management", "git", 
                "machine learning", "deep learning", "nlp", "linux", "agile"}
    _skills_set = fallback
    return _skills_set

def extract_skills(text: str) -> set:
    """
    Extracts skills from text using an optimized n-gram lookup against the skills set.
    This runs in O(words) time rather than O(skills_in_dataset) time.
    """
    skills_vocab = load_skills_set()
    found_skills = set()
    
    # Tokenize text (keep special characters like +, #, . for C++, C#, .NET)
    # Convert text to lowercase
    text_lower = text.lower()
    
    # Replace common formatting characters but preserve skill markers
    words = re.findall(r'\b[a-z0-9+#.]+\b', text_lower)
    
    n = len(words)
    # Check 1-grams, 2-grams, and 3-grams
    for i in range(n):
        # 1-gram
        g1 = words[i]
        if g1 in skills_vocab:
            found_skills.add(g1)
            
        # 2-gram
        if i < n - 1:
            g2 = f"{words[i]} {words[i+1]}"
            if g2 in skills_vocab:
                found_skills.add(g2)
                
        # 3-gram
        if i < n - 2:
            g3 = f"{words[i]} {words[i+1]} {words[i+2]}"
            if g3 in skills_vocab:
                found_skills.add(g3)
                
    # Also perform a quick direct search for common skills with special chars that might get split
    special_skills = ['c++', 'c#', '.net', 'node.js', 'react.js', 'vue.js']
    for s in special_skills:
        if s in text_lower:
            # Check with a boundary check
            # For .net, we check word boundary at end
            pattern = rf"\b{re.escape(s)}" if s.startswith('.') else rf"{re.escape(s)}\b"
            if re.search(pattern, text_lower):
                found_skills.add(s)
                
    return found_skills

def calculate_ats_score(resume_text: str, job_description: str) -> int:
    """
    Calculates a realistic ATS score (0-100) combining Skill Match Ratio (75%) 
    and TF-IDF Cosine Semantic Similarity (25%).
    """
    cleaned_resume = clean_text(resume_text)
    cleaned_jd = clean_text(job_description)
    
    if not cleaned_resume or not cleaned_jd:
        return 0
        
    try:
        # 1. Cosine similarity
        vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        tfidf = vectorizer.fit_transform([cleaned_resume, cleaned_jd])
        cosine_sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
        
        # Scale cosine similarity (since typical overlap is between 0.05 and 0.35)
        # 0.33 or higher maps to 100% semantic match
        scaled_cosine = min(cosine_sim * 3.0, 1.0)
        
        # 2. Hard Skills Match Ratio
        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(job_description)
        
        if jd_skills:
            matched_skills = jd_skills & resume_skills
            skill_match_ratio = len(matched_skills) / len(jd_skills)
            # Weighted average: 75% Skills + 25% Semantic Vocabulary
            ats_score = (skill_match_ratio * 0.75) + (scaled_cosine * 0.25)
        else:
            ats_score = scaled_cosine
            
        return int(round(ats_score * 100))
    except Exception as e:
        logger.error(f"Error calculating Cosine Similarity: {e}")
        return 0

def analyze_skill_gap(resume_text: str, job_description: str) -> dict:
    """
    Identifies present and missing skills based on the Job Description and Resume.
    """
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(job_description)
    
    missing_skills = list(jd_skills - resume_skills)
    matched_skills = list(jd_skills & resume_skills)
    
    return {
        "matched_skills": sorted(matched_skills),
        "missing_skills": sorted(missing_skills),
        "resume_skills": sorted(list(resume_skills)),
        "job_skills": sorted(list(jd_skills))
    }

def generate_suggestions(resume_text: str, missing_skills: list) -> list:
    """
    Generates rule-based improvement suggestions for the resume.
    """
    suggestions = []
    
    # 1. Contact Information Checks
    has_email = bool(re.search(r'\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b', resume_text))
    has_phone = bool(re.search(r'\b\d{3}[-.\s]??\d{3}[-.\s]??\d{4}\b', resume_text) or re.search(r'\+\d{1,4}', resume_text))
    has_linkedin = "linkedin.com" in resume_text.lower()
    
    if not has_email:
        suggestions.append("Add your email address in a clear header section.")
    if not has_phone:
        suggestions.append("Add a contact phone number.")
    if not has_linkedin:
        suggestions.append("Include your LinkedIn profile link to improve social presence.")
        
    # 2. Section Checks
    resume_lower = resume_text.lower()
    sections = {
        "summary": ["summary", "objective", "profile"],
        "experience": ["experience", "employment", "history", "work history"],
        "education": ["education", "academic", "university", "college"],
        "skills": ["skills", "technologies", "expertise", "core competencies"]
    }
    
    for sec_name, keywords in sections.items():
        found = False
        for kw in keywords:
            # Check for keyword with word boundaries or header pattern
            if re.search(rf"\b{kw}\b", resume_lower):
                found = True
                break
        if not found:
            suggestions.append(f"Structure your resume with an explicit '{sec_name.capitalize()}' section.")
            
    # 3. Resume Length check
    words_count = len(resume_text.split())
    if words_count < 150:
        suggestions.append("Your resume seems very brief. Expand on your professional experience and specific project details.")
    elif words_count > 1200:
        suggestions.append("Your resume is quite long. Consider condensing it to 1-2 pages (approx. 400-800 words) for readability.")
        
    # 4. Action verb suggestions
    action_verbs = ["led", "managed", "developed", "designed", "architected", "implemented", "optimized", "reduced", "increased"]
    has_verbs = any(re.search(rf"\b{verb}\b", resume_lower) for verb in action_verbs)
    if not has_verbs:
        suggestions.append("Use strong action verbs (e.g., 'implemented', 'optimized', 'led') to describe your responsibilities.")
        
    # 5. Missing Skill suggestions
    if missing_skills:
        top_missing = missing_skills[:4]
        suggestions.append(f"Integrate these missing key skills into your resume: {', '.join(top_missing)}.")
        
    return suggestions
