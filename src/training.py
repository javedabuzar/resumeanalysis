import pandas as pd
import numpy as np
import os
import pickle
import logging
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import mlflow
import mlflow.sklearn

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from src.preprocessing import clean_text

def train_pipeline():
    dataset_path = "dataset/cleaned_resume_dataset.csv"
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    if not os.path.exists(dataset_path):
        logger.error(f"Cleaned dataset not found at {dataset_path}. Run build_dataset.py first.")
        return

    logger.info("Loading cleaned resume dataset...")
    df = pd.read_csv(dataset_path)
    
    logger.info(f"Dataset shape: {df.shape}")
    logger.info("Category distribution:\n" + str(df['category'].value_counts()))

    # Clean text column
    logger.info("Cleaning resume texts...")
    df['cleaned_resume'] = df['resume_text'].apply(clean_text)
    
    # Remove empty rows after cleaning
    df = df[df['cleaned_resume'].str.strip() != ""]
    
    X = df['cleaned_resume']
    y = df['category']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    logger.info(f"Train set size: {len(X_train)}, Test set size: {len(X_test)}")
    
    # Fit TF-IDF Vectorizer
    logger.info("Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=8000,
        sublinear_tf=True
    )
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Setup MLflow experiment
    mlflow.set_experiment("AI_Resume_Analyzer_Experiment")
    
    # Train and evaluate Multinomial Naive Bayes
    logger.info("Training Multinomial Naive Bayes...")
    nb_model = MultinomialNB(alpha=0.1)
    
    with mlflow.start_run(run_name="Naive_Bayes"):
        nb_model.fit(X_train_vec, y_train)
        nb_preds = nb_model.predict(X_test_vec)
        nb_acc = accuracy_score(y_test, nb_preds)
        
        logger.info(f"Naive Bayes Accuracy: {nb_acc:.4f}")
        print("Naive Bayes Classification Report:")
        print(classification_report(y_test, nb_preds))
        
        # Log to MLflow
        mlflow.log_param("model_type", "MultinomialNB")
        mlflow.log_param("alpha", 0.1)
        mlflow.log_param("ngram_range", "1-2")
        mlflow.log_param("max_features", 8000)
        mlflow.log_metric("accuracy", nb_acc)
        mlflow.sklearn.log_model(nb_model, "naive_bayes_model")

    # Train and evaluate Logistic Regression
    logger.info("Training Logistic Regression...")
    lr_model = LogisticRegression(
        max_iter=500,
        C=1.0,
        random_state=42
    )
    
    with mlflow.start_run(run_name="Logistic_Regression"):
        lr_model.fit(X_train_vec, y_train)
        lr_preds = lr_model.predict(X_test_vec)
        lr_acc = accuracy_score(y_test, lr_preds)
        
        logger.info(f"Logistic Regression Accuracy: {lr_acc:.4f}")
        print("Logistic Regression Classification Report:")
        print(classification_report(y_test, lr_preds))
        
        # Log to MLflow
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("C", 1.0)
        mlflow.log_param("max_iter", 500)
        mlflow.log_param("ngram_range", "1-2")
        mlflow.log_param("max_features", 8000)
        mlflow.log_metric("accuracy", lr_acc)
        mlflow.sklearn.log_model(lr_model, "logistic_regression_model")

    # Choose best model
    if lr_acc >= nb_acc:
        best_model_name = "Logistic Regression"
        best_model = lr_model
        best_acc = lr_acc
    else:
        best_model_name = "Multinomial Naive Bayes"
        best_model = nb_model
        best_acc = nb_acc
        
    logger.info(f"Best model is {best_model_name} with Accuracy {best_acc:.4f}")
    
    # Save best model and vectorizer
    best_model_path = os.path.join(models_dir, "model.pkl")
    vectorizer_path = os.path.join(models_dir, "vectorizer.pkl")
    
    logger.info(f"Saving best model to {best_model_path}...")
    with open(best_model_path, "wb") as f:
        pickle.dump(best_model, f)
        
    logger.info(f"Saving vectorizer to {vectorizer_path}...")
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)
        
    logger.info("Training pipeline completed successfully!")

if __name__ == "__main__":
    train_pipeline()
