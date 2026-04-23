"""Quick test of the prediction module"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from predict import get_predictor

print("\n" + "="*60)
print("TESTING PREDICTION MODULE")
print("="*60 + "\n")

# Load predictor
predictor = get_predictor()

# Test messages
test_messages = [
    "Congratulations! You won a free iPhone!",
    "Hey, how are you doing? Let's meet up soon.",
    "LIMITED TIME OFFER! Click here to claim your prize!"
]

for msg in test_messages:
    result = predictor.predict(msg)
    print(f"Message: {msg}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2f}%\n")

print("="*60)
print("TEST COMPLETE!")
print("="*60)
