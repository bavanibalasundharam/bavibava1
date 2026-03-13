import pandas as pd
import joblib
import os
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from backend.main import ensemble_predict, load_models
from utils import clean_text

DATASET_PATH = "Tamil-News-Headlines.csv"

def evaluate_full_dataset():
    """
    Evaluates the current ensemble model (including heuristics) on the full dataset.
    Identifies specific failure cases and patterns.
    """
    print("Loading dataset...")
    try:
        df = pd.read_csv(DATASET_PATH)
        df = df[['News', 'Authenticity']].dropna()
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    print("Loading models...")
    load_models()
    
    y_true = []
    y_pred = []
    failures = [] # (Text, True Label, Predicted Label, Confidence)
    
    print(f"Evaluating {len(df)} samples...")
    
    # Iterate through dataset
    for index, row in df.iterrows():
        text = row['News']
        actual_label = row['Authenticity'] # 0 = Real, 1 = Fake
        
        try:
            # Predict using MAIN APP LOGIC (to capture heuristics)
            result = ensemble_predict(text)
            prediction_str = result["prediction"]
            confidence = result["confidence"]
            
            # Convert string prediction back to int label for comparison
            predicted_label = 1 if prediction_str == "Fake" else 0
            
            y_true.append(actual_label)
            y_pred.append(predicted_label)
            
            # Check for failure
            if actual_label != predicted_label:
                failures.append({
                    "text": text,
                    "actual": "Fake (1)" if actual_label == 1 else "Real (0)",
                    "predicted": prediction_str,
                    "confidence": confidence
                })
                
        except Exception as e:
            print(f"Error predicting sample {index}: {e}")
            continue

    # Calculate Metrics
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=['Real', 'Fake'])
    cm = confusion_matrix(y_true, y_pred)
    
    print("\n" + "="*50)
    print(f"OVERALL ACCURACY: {accuracy:.4f}")
    print("="*50)
    print("\nCLASSIFICATION REPORT:")
    print(report)
    print("\nCONFUSION MATRIX:")
    print(f"[TN FP]")
    print(f"[FN TP]")
    print(cm)
    
    print("\n" + "="*50)
    print(f"ANALYSIS OF FAILURES ({len(failures)} total errors)")
    print("First 20 Failures:")
    
    for i, fail in enumerate(failures[:20]):
        print(f"\n{i+1}. Text: {fail['text']}")
        print(f"   Actual: {fail['actual']} | Predicted: {fail['predicted']} (Conf: {fail['confidence']})")
        
    # Analyze breakdown
    fp_count = cm[0][1] # Real predicted as Fake
    fn_count = cm[1][0] # Fake predicted as Real
    
    print("\n" + "="*50)
    print(f"SUMMARY:")
    print(f"False Positives (Real -> Fake): {fp_count} (Flagging innocent news)")
    print(f"False Negatives (Fake -> Real): {fn_count} (Missed hoaxes)")
    
    if fp_count > fn_count:
        print("-> MAJOR ISSUE: Over-aggressive fake detection. We need to Whitelist trusted terms.")
    else:
        print("-> MAJOR ISSUE: Missing fake patterns. We need more suspicious keywords or training data.")

if __name__ == "__main__":
    evaluate_full_dataset()
