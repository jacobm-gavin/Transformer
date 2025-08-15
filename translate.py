#!/usr/bin/env python3
"""
Quick translation script - translate a single sentence
Usage: python translate.py "Hello world"
"""

import sys
from inference import TransformerTranslator, find_latest_model

def main():
    if len(sys.argv) < 2:
        print("Usage: python translate.py \"Your English sentence here\"")
        print("Example: python translate.py \"Hello, how are you?\"")
        return
    
    # Get the sentence to translate
    english_sentence = " ".join(sys.argv[1:])
    
    # Find latest model
    model_path = find_latest_model()
    if model_path is None:
        print("❌ No trained model found. Please train your model first.")
        return
    
    # Load translator
    print(f"Loading model: {model_path}")
    translator = TransformerTranslator(model_path, 'data/en-fr.csv')
    
    # Translate
    print("\n" + "="*50)
    translation = translator.translate(english_sentence, beam_size=3)  # Use beam search
    print("="*50)

if __name__ == "__main__":
    main()
