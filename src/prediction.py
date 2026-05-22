import os
import pickle
import logging
import numpy as np
from src.preprocessing import clean_text

logger = logging.getLogger(__name__)

class PredictionEngine:
    """
    Thread-safe Prediction Engine that loads model and vectorizer once,
    and runs classification on resume text.
    """
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.model_path = os.path.join(models_dir, "model.pkl")
        self.vectorizer_path = os.path.join(models_dir, "vectorizer.pkl")
        self.model = None
        self.vectorizer = None
        self.classes = None
        self.load_artifacts()

    def load_artifacts(self):
        """
        Loads the pickled model and vectorizer from disk.
        """
        logger.info(f"Loading ML artifacts from {self.models_dir}...")
        if not os.path.exists(self.model_path) or not os.path.exists(self.vectorizer_path):
            logger.error("Model artifacts not found. Make sure model.pkl and vectorizer.pkl exist.")
            raise FileNotFoundError(f"ML artifacts not found in {self.models_dir}. Please run training first.")
            
        try:
            with open(self.model_path, "rb") as f:
                self.model = pickle.load(f)
            with open(self.vectorizer_path, "rb") as f:
                self.vectorizer = pickle.load(f)
                
            self.classes = self.model.classes_
            logger.info("Successfully loaded ML model and vectorizer.")
        except Exception as e:
            logger.error(f"Error loading model artifacts: {e}")
            raise e

    def predict(self, resume_text: str) -> dict:
        """
        Cleans the input resume text, predicts the job category,
        and returns the top 3 predictions with confidence scores.
        """
        cleaned_text = clean_text(resume_text)
        if not cleaned_text:
            return {
                "job_role": "Unknown",
                "confidence": 0.0,
                "top_predictions": ["Unknown"],
                "top_confidences": [0.0]
            }
            
        try:
            # Transform text
            vec_text = self.vectorizer.transform([cleaned_text])
            
            # Predict probabilities
            probs = self.model.predict_proba(vec_text)[0]
            
            # Get top indices sorted descending
            top_idx = np.argsort(probs)[::-1]
            
            top_predictions = []
            top_confidences = []
            
            # Extract top 3
            for i in range(min(3, len(top_idx))):
                idx = top_idx[i]
                top_predictions.append(str(self.classes[idx]))
                top_confidences.append(float(probs[idx]))
                
            return {
                "job_role": top_predictions[0],
                "confidence": round(top_confidences[0], 4),
                "top_predictions": top_predictions,
                "top_confidences": [round(c, 4) for c in top_confidences]
            }
        except Exception as e:
            logger.error(f"Error during ML inference: {e}")
            return {
                "job_role": "Error",
                "confidence": 0.0,
                "top_predictions": ["Error"],
                "top_confidences": [0.0]
            }

# Singleton instance placeholder
_prediction_engine = None

def get_prediction_engine(models_dir: str = "models") -> PredictionEngine:
    """
    Returns a singleton instance of the PredictionEngine.
    """
    global _prediction_engine
    if _prediction_engine is None:
        _prediction_engine = PredictionEngine(models_dir)
    return _prediction_engine
