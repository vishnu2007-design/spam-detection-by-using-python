"""
Simple CLI Application for SMS Spam Detection
Allows users to input messages and get spam predictions
"""

import os
import sys

# Add src directory to path so we can import predict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from predict import get_predictor


def main():
    """Main function to run the spam detection CLI app."""
    
    print("\n" + "="*60)
    print("SMS SPAM DETECTION SYSTEM")
    print("="*60)
    
    # Load model
    try:
        predictor = get_predictor()
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        return
    
    # Main loop
    while True:
        print("\n" + "-"*60)
        print("Enter an SMS message to check for spam (or 'quit' to exit):")
        print("-"*60)
        
        user_input = input("\n>> ").strip()
        
        # Check for exit command
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nThank you for using SMS Spam Detector. Goodbye!")
            break
        
        # Validate input
        if not user_input:
            print("Please enter a valid message.")
            continue
        
        # Make prediction
        try:
            result = predictor.predict(user_input)
            
            print("\n" + "="*60)
            print(f"RESULT: {result['prediction'].upper()}")
            print("="*60)
            print(f"Confidence: {result['confidence']:.2f}%")
            print(f"Spam Probability: {result['spam_probability']:.2f}%")
            
        except Exception as e:
            print(f"Error making prediction: {e}")


if __name__ == "__main__":
    main()
