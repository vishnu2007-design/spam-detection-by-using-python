"""
Simple SMS Spam Detection Model Training Script
Trains a Naive Bayes model to detect spam messages
"""

import pandas as pd
import pickle
import os
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


def clean_text(text):
    """
    Clean text: lowercase and remove punctuation
    
    Args:
        text (str): Raw text
        
    Returns:
        str: Cleaned text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    return text


def main():
    """Main function to train and save the spam detection model"""
    
    # Step 1: Get the project directory
    # This script is in src/ folder, so go up one level to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    
    # Define paths
    data_path = os.path.join(project_dir, "data", "spam.csv")
    model_path = os.path.join(project_dir, "model", "model.pkl")
    vectorizer_path = os.path.join(project_dir, "model", "vectorizer.pkl")
    
    # Check if dataset exists
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        print("Please download spam.csv from Kaggle and place it in the data/ folder")
        return
    
    print("="*60)
    print("SMS SPAM DETECTION - MODEL TRAINING")
    print("="*60)
    
    # Step 1: Load dataset from data/spam.csv using pandas
    print("\n1. Loading dataset...")
    df = pd.read_csv(data_path, encoding='latin-1')
    print(f"   Dataset loaded: {df.shape[0]} messages")
    
    # Step 2-4: Keep only columns v1 and v2, rename to label and message
    print("\n2. Processing columns...")
    df = df[['v1', 'v2']]  # Keep only columns v1 and v2
    df = df.rename(columns={'v1': 'label', 'v2': 'message'})  # Rename columns
    
    # Step 5: Convert label: ham=0, spam=1
    print("\n3. Converting labels...")
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    print(f"   Ham (0): {(df['label'] == 0).sum()}")
    print(f"   Spam (1): {(df['label'] == 1).sum()}")
    
    # Step 6: Clean text (lowercase, remove punctuation)
    print("\n4. Cleaning text...")
    df['message'] = df['message'].apply(clean_text)
    print("   Text cleaning completed")
    
    # Step 8: Split data (train/test 80-20)
    print("\n5. Splitting data (80-20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['message'],
        df['label'],
        test_size=0.2,
        random_state=42
    )
    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")
    
    # Step 7: Use TfidfVectorizer
    print("\n6. Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, lowercase=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(f"   Features created: {X_train_vec.shape[1]}")
    
    # Step 9: Train MultinomialNB model
    print("\n7. Training Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    print("   Model trained successfully")
    
    # Step 10: Print accuracy
    print("\n8. Evaluating model...")
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Step 11: Save model as model/model.pkl
    print("\n9. Saving model...")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"   Model saved to: {model_path}")
    
    # Step 12: Save vectorizer as model/vectorizer.pkl using pickle
    print("\n10. Saving vectorizer...")
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"   Vectorizer saved to: {vectorizer_path}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\nModel is ready for predictions!")
    print(f"Next step: Run 'python app.py' to use the spam detector")


if __name__ == "__main__":
    main()
