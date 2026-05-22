"""
AWS Lambda entry point for the AI Resume Analyzer FastAPI application.

Mangum wraps the ASGI FastAPI app so AWS Lambda can invoke it via API Gateway
(HTTP API or REST API proxy integration).

Lambda configuration:
  Handler: app.lambda_handler.handler
  Runtime: Image (uses Dockerfile.lambda)
"""

from mangum import Mangum
from app.main import app

# Mangum converts Lambda events (API Gateway, ALB) into ASGI-compatible calls.
# lifespan="off" because Lambda doesn't support persistent startup/shutdown events
# reliably across cold starts — model loading is handled lazily inside the app.
handler = Mangum(app, lifespan="off")
