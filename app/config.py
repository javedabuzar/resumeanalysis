import os
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

class Settings:
    APP_NAME: str = "AI Resume SaaS API"
    API_VERSION: str = "1.0.0"
    
    # Security Configurations
    # Default developer key is provided for easy local testing if not in .env
    API_KEY: str = os.environ.get("API_KEY", "dev-secret-key-123")
    JWT_SECRET: str = os.environ.get("JWT_SECRET", "super-secret-jwt-key-987654321")
    
    # AWS Credentials and S3 config
    AWS_ACCESS_KEY_ID: str = os.environ.get("AWS_ACCESS_KEY_ID", "")
    AWS_SECRET_ACCESS_KEY: str = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
    AWS_REGION: str = os.environ.get("AWS_REGION", "us-east-1")
    S3_BUCKET_NAME: str = os.environ.get("S3_BUCKET_NAME", "ai-resume-saas-bucket")

settings = Settings()
