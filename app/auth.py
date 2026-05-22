from fastapi import Security, HTTPException, status
from fastapi.security.api_key import APIKeyHeader
from app.config import settings

# Name of the header where API key is expected
API_KEY_NAME = "X-API-KEY"
api_key_header_scheme = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

async def verify_api_key(api_key: str = Security(api_key_header_scheme)) -> str:
    """
    FastAPI dependency to verify header-based API key.
    Checks if X-API-KEY matches the configured key.
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key is missing in X-API-KEY header.",
        )
        
    if api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key. Access denied.",
        )
        
    return api_key
