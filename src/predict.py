"""
Simple Prediction Module for SMS Spam Detection
Loads trained model and makes predictions on new messages
"""

import pickle
import os
import string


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


class SpamPredictor:
    """Class to handle spam prediction using trained model."""
    
    def __init__(self, model_path, vectorizer_path):
        """
        Initialize predictor with saved model and vectorizer.
        
        Args:
            model_path (str): Path to saved model.pkl
            vectorizer_path (str): Path to saved vectorizer.pkl
        """
        self.model = None
        self.vectorizer = None
        self.load_model(model_path, vectorizer_path)
    
    def load_model(self, model_path, vectorizer_path):
        """
        Load model and vectorizer from pickle files.
        
        Args:
            model_path (str): Path to model.pkl
            vectorizer_path (str): Path to vectorizer.pkl
        """
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            raise FileNotFoundError(
                f"Model or vectorizer not found at:\n"
                f"  Model: {model_path}\n"
                f"  Vectorizer: {vectorizer_path}\n"
                f"Please train the model first using: python src/train_model.py"
            )
        
        print(f"Loading model from {model_path}...")
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        print(f"Loading vectorizer from {vectorizer_path}...")
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        print("Model loaded successfully!\n")
    
    def predict(self, text):
        """
        Predict if a message is spam or not.
        
        Args:
            text (str): SMS message to classify
            
        Returns:
            dict: Prediction result with label and confidence
        """
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model not loaded. Please initialize SpamPredictor first.")
        
        # Clean text
        cleaned_text = clean_text(text)
        
        # Vectorize text
        text_vectorized = self.vectorizer.transform([cleaned_text])
        
        # Make prediction
        prediction = self.model.predict(text_vectorized)[0]
        
        # Get prediction probability
        prediction_prob = self.model.predict_proba(text_vectorized)[0]
        
        # Prepare result
        result = {
            'original_text': text,
            'cleaned_text': cleaned_text,
            'prediction': 'Spam' if prediction == 1 else 'Not Spam',
            'confidence': max(prediction_prob) * 100,
            'spam_probability': prediction_prob[1] * 100
        }
        
        return result


def get_predictor():
    """
    Get a SpamPredictor instance with absolute paths.
    
    Returns:
        SpamPredictor: Initialized predictor
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    
    model_path = os.path.join(project_dir, "model", "model.pkl")
    vectorizer_path = os.path.join(project_dir, "model", "vectorizer.pkl")
    
    return SpamPredictor(model_path, vectorizer_path)


if __name__ == "__main__":
    # Example usage - test the predictor
    print("="*60)
    print("SMS SPAM DETECTION - PREDICTOR TEST")
    print("="*60 + "\n")
    
    predictor = get_predictor()
    
    # Example test messages
    test_messages = [
        "Congratulations! You've won a free iPhone. Claim now!",
        "Hey, how are you doing? Let's meet up soon.",
        "Limited time offer! Click here to get 50% discount!"
    ]
    
    for message in test_messages:
        result = predictor.predict(message)
        print(f"Message: {result['original_text']}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2f}%\n")
