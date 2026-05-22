import sys
import logging
import os

# Set API_KEY environment variable before importing main app in api tests
os.environ["API_KEY"] = "test-secret-key-123"

from tests.test_ml import test_clean_text
from tests.test_api import (
    test_health_check,
    test_predict_unauthorized,
    test_predict_forbidden,
    test_predict_success,
    test_upload_resume_success
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("TestRunner")

def main():
    logger.info("Initializing manual test execution...")
    
    tests = [
        ("test_clean_text", test_clean_text),
        ("test_health_check", test_health_check),
        ("test_predict_unauthorized", test_predict_unauthorized),
        ("test_predict_forbidden", test_predict_forbidden),
        ("test_predict_success", test_predict_success),
        ("test_upload_resume_success", test_upload_resume_success)
    ]
    
    passed_count = 0
    failed_count = 0
    
    for name, test_func in tests:
        try:
            logger.info(f"Running test: {name}...")
            test_func()
            logger.info(f"SUCCESS: {name} passed.")
            passed_count += 1
        except Exception as e:
            logger.error(f"FAILURE: {name} failed with error: {e}")
            import traceback
            traceback.print_exc()
            failed_count += 1
            
    logger.info("=" * 50)
    logger.info(f"Test Summary: {passed_count} Passed, {failed_count} Failed")
    logger.info("=" * 50)
    
    if failed_count > 0:
        logger.error("Some tests failed.")
        sys.exit(1)
    else:
        logger.info("All tests completed successfully!")
        sys.exit(0)

if __name__ == "__main__":
    main()
