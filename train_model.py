import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

def clean_text(text):
    """Clean and preprocess text"""
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    print("="*60)
    print("SPAM CLASSIFICATION MODEL TRAINING")
    print("="*60)
    
    # Load dataset
    try:
        data = pd.read_csv('spam_dataset.csv')
        print(f"✓ Dataset loaded: {len(data)} samples")
    except:
        print("✗ Dataset not found. Please ensure 'spam_dataset.csv' exists")
        return
    
    # Check required columns
    if 'text' not in data.columns or 'label' not in data.columns:
        print("✗ Dataset must contain 'text' and 'label' columns")
        return
    
    # Data cleaning
    print("✓ Cleaning text data...")
    data['clean_text'] = data['text'].apply(clean_text)
    
    # Display dataset info
    print(f"\nDataset Statistics:")
    print(f"Total samples: {len(data)}")
    print(f"Spam emails: {sum(data['label'])} ({sum(data['label'])/len(data)*100:.1f}%)")
    print(f"Ham emails: {len(data) - sum(data['label'])} ({(len(data) - sum(data['label']))/len(data)*100:.1f}%)")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        data['clean_text'], data['label'], test_size=0.2, random_state=42, stratify=data['label']
    )
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Testing set: {len(X_test)} samples")
    
    # Feature extraction
    print("\n✓ Extracting features (TF-IDF)...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Train model
    print("✓ Training Naive Bayes classifier...")
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)
    
    # Evaluate
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    train_pred = model.predict(X_train_tfidf)
    test_pred = model.predict(X_test_tfidf)
    
    print(f"Training Accuracy: {accuracy_score(y_train, train_pred):.4f} ({accuracy_score(y_train, train_pred)*100:.2f}%)")
    print(f"Testing Accuracy: {accuracy_score(y_test, test_pred):.4f} ({accuracy_score(y_test, test_pred)*100:.2f}%)")
    
    print("\nClassification Report:")
    print(classification_report(y_test, test_pred, target_names=['Ham', 'Spam']))
    
    # Save model
    print("\n" + "="*60)
    print("SAVING MODEL")
    print("="*60)
    
    joblib.dump(model, 'models/spam_model.pkl')
    joblib.dump(vectorizer, 'models/vectorizer.pkl')
    
    print("✓ Model saved as 'models/spam_model.pkl'")
    print("✓ Vectorizer saved as 'models/vectorizer.pkl'")
    print("\n✓ Training completed successfully!")

if __name__ == '__main__':
    main()