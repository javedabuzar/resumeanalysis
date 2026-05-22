import re

def clean_text(text: str) -> str:
    """
    Cleans raw resume or job description text for NLP and ML operations.
    
    Processing steps:
    1. Convert to lowercase.
    2. Remove email addresses and URLs.
    3. Remove numbers and special characters (keeping only letters and spaces).
    4. Remove extra whitespaces.
    """
    if not isinstance(text, str):
        return ""
        
    # Convert to lowercase
    text = text.lower()
    
    # Replace newlines, carriage returns, and tabs with single space
    text = re.sub(r'[\r\n\t]+', ' ', text)
    
    # Remove email addresses
    text = re.sub(r'\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b', ' ', text)
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    
    # Remove phone numbers (optional, but good for privacy and noise reduction)
    text = re.sub(r'\b\d{3}[-.\s]??\d{3}[-.\s]??\d{4}\b', ' ', text)
    
    # Remove any standalone numbers
    text = re.sub(r'\b\d+\b', ' ', text)
    
    # Remove special characters (keep only letters and spaces)
    # The requirement is: "remove special characters, numbers, extra spaces"
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # Remove extra spaces and strip
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
