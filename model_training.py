import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utils import clean_text

MODELS_DIR = "models"
DATASET_PATH = "Tamil-News-Headlines.csv"

# Ensure models directory exists
if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)

def train_and_save_models():
    """
    Loads dataset, cleans text, trains models, evaluates them, and saves artifacts.
    Returns evaluation metrics.
    """
    try:
        print("Loading datasets...")
        # Load dataset
        df = pd.read_csv(DATASET_PATH)
        
        # Use only relevant columns
        if 'News' not in df.columns or 'Authenticity' not in df.columns:
             # Handle missing columns gracefully 
             # (though in this context we know they exist from previous check)
             raise ValueError("Dataset must contain 'News' and 'Authenticity' columns")
        
        df = df[['News', 'Authenticity']].dropna()
        
        print("Cleaning text...")
        # Clean text
        df['Cleaned_News'] = df['News'].apply(clean_text)
        
        X = df['Cleaned_News']
        y = df['Authenticity']
        
        print("Splitting data...")
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # TF-IDF Vectorization
        vectorizer = TfidfVectorizer(max_features=5000)
        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)
        
        # Save vectorizer
        joblib.dump(vectorizer, os.path.join(MODELS_DIR, "vectorizer.joblib"))
        
        # Initialize models
        # Note: SVC with probability=True for confidence scores later if needed, 
        # but for simple majority voting, we just need predict()
        # Linear Kernel SVM requested. 
        # Using SVC(kernel='linear', probability=True) allows probability estimation
        models = {
            "mnb": MultinomialNB(),
            "svm": SVC(kernel='linear', probability=True, random_state=42),
            "lr": LogisticRegression(max_iter=1000, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            # Train model
            model.fit(X_train_tfidf, y_train)
            
            # Predict
            y_pred = model.predict(X_test_tfidf)
            
            # Calculate metrics
            metrics = {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, average='binary')),
                "recall": float(recall_score(y_test, y_pred, average='binary')),
                "f1_score": float(f1_score(y_test, y_pred, average='binary'))
            }
            results[name] = metrics
            
            # Save model
            joblib.dump(model, os.path.join(MODELS_DIR, f"{name}_model.joblib"))
            
        return results

    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    print(train_and_save_models())
