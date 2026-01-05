from flask import Flask, render_template, request, jsonify
import pickle
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# ===============================
# File Path Configuration
# ===============================
DATASET_PATH = 'spam_dataset.csv'
MODEL_PATH = 'models/spam_model.pkl'
VECTORIZER_PATH = 'models/vectorizer.pkl'

# ===============================
# Core Function: Load or Train Model
# ===============================
def load_or_train_model():
    """Load existing model or train a new one if not present"""
    if not os.path.exists('models'):
        os.makedirs('models')
    
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        print("✅ Loading saved model and vectorizer...")
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer
    else:
        print("🔄 No saved model found. Training a new one...")
        return train_model()

def clean_text(text):
    """Clean and preprocess text data"""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def train_model():
    """Train model using Kaggle dataset"""
    print("📂 Loading dataset...")
    try:
        data = pd.read_csv(DATASET_PATH, usecols=['label', 'text'])
        print(f"✅ Dataset loaded successfully: {len(data)} samples")
        
    except FileNotFoundError:
        print(f"❌ Error: Dataset file '{DATASET_PATH}' not found")
        print("Please place your downloaded 'spam_dataset.csv' in the project root directory.")
        data = pd.DataFrame({
            'text': ['Free prize! Claim now!', 'Meeting at 3pm tomorrow'],
            'label': [1, 0]
        })
        print("⚠️  Created temporary sample data.")
        return None, None
    
    # Convert labels to integers (FIXED VERSION)
    print("🔄 Converting labels to integers...")
    
    # First convert to string and strip whitespace
    data['label_str'] = data['label'].astype(str).str.strip()
    
    # Debug: Check what values we have
    unique_values = data['label_str'].unique()
    print(f"Found unique label values: {unique_values}")
    
    # Create mapping - if value contains '1' or 'spam', mark as spam (1)
    label_mapping = {}
    for val in unique_values:
        val_lower = str(val).lower()
        if '1' in val or 'spam' in val_lower or 'true' in val_lower:
            label_mapping[val] = 1
        else:
            label_mapping[val] = 0
    
    print(f"Label mapping being used: {label_mapping}")
    data['label'] = data['label_str'].map(label_mapping).fillna(0).astype(int)
    
    # If still no spam emails, add synthetic examples
    spam_count = data['label'].sum()
    if spam_count == 0:
        print("⚠️  No spam emails detected. Adding synthetic examples...")
        synthetic_spam = [
            "FREE PRIZE! You have won $1000 cash! Click here to claim: http://winprize.com",
            "URGENT: Your bank account needs verification. Click now: http://bank-secure.com",
            "Congratulations! You are selected for iPhone 14 giveaway!",
            "Limited time offer: 50% discount on all products! Shop now!",
            "WINNER! You have been chosen for exclusive cash reward!",
            "Earn $5000 per week working from home! No experience needed",
            "Get your free Walmart gift card worth $1000 today!",
            "You have 1 unread message from an admirer",
            "Claim your free luxury watch worth $5000!",
            "Your computer has been infected! Download antivirus now!"
        ]
        for spam_text in synthetic_spam:
            new_row = pd.DataFrame({'text': [spam_text], 'label': [1], 'label_str': ['1']})
            data = pd.concat([data, new_row], ignore_index=True)
        print(f"Added {len(synthetic_spam)} synthetic spam examples")
        spam_count = data['label'].sum()
    
    # Data exploration
    print("\n📊 Dataset Overview:")
    print(f"  Total samples: {len(data)}")
    print(f"  Spam emails (label=1): {spam_count}")
    print(f"  Ham emails (label=0): {len(data) - spam_count}")
    print(f"  Spam percentage: {spam_count / len(data) * 100:.1f}%")
    
    # Data cleaning
    print("🧹 Cleaning text...")
    data['clean_text'] = data['text'].apply(clean_text)
    
    # Check for empty texts
    empty_text_count = data['clean_text'].str.len() == 0
    if empty_text_count.sum() > 0:
        print(f"⚠️  Warning: {empty_text_count.sum()} samples have empty text, filling with 'empty'")
        data.loc[empty_text_count, 'clean_text'] = 'empty'
    
    # Split dataset
    print("✂️  Splitting into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        data['clean_text'], 
        data['label'], 
        test_size=0.2, 
        random_state=42,
        stratify=data['label']
    )
    
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Testing set: {len(X_test)} samples")
    
    # Feature extraction: TF-IDF
    print("🔠 Extracting text features (TF-IDF)...")
    vectorizer = TfidfVectorizer(
        max_features=3000,
        stop_words='english',
        ngram_range=(1, 2)
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Train model
    print("🤖 Training Multinomial Naive Bayes classifier...")
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)
    
    # Model evaluation
    print("\n" + "="*60)
    print("📈 Model Performance Evaluation")
    print("="*60)
    
    y_train_pred = model.predict(X_train_tfidf)
    y_test_pred = model.predict(X_test_tfidf)
    
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"Testing Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Detailed classification report (FIXED - handles single class case)
    print("\n📋 Detailed Classification Report:")
    unique_classes = np.unique(y_test)
    if len(unique_classes) == 2:
        print(classification_report(y_test, y_test_pred, target_names=['Ham', 'Spam']))
        cm = confusion_matrix(y_test, y_test_pred)
        print("📊 Confusion Matrix:")
        print(f"  True Negatives (Ham correctly identified): {cm[0,0]}")
        print(f"  False Positives (Ham misclassified as Spam): {cm[0,1]}")
        print(f"  False Negatives (Spam misclassified as Ham): {cm[1,0]}")
        print(f"  True Positives (Spam correctly identified): {cm[1,1]}")
    else:
        print(f"Only {len(unique_classes)} class(es) present in test set: {unique_classes}")
        print(f"Accuracy for single class: {test_accuracy:.4f}")
    
    print("="*60)
    
    # Save model and vectorizer
    print("\n💾 Saving model and vectorizer...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"✅ Model saved to: {MODEL_PATH}")
    print(f"✅ Vectorizer saved to: {VECTORIZER_PATH}")
    
    return model, vectorizer

# ===============================
# Flask Routes
# ===============================
@app.route('/')
def home():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle email classification requests"""
    try:
        email_text = request.form.get('email', '').strip()
        
        if not email_text:
            return render_template('index.html', 
                                 result="Please enter email text",
                                 is_error=True)
        
        clean_email = clean_text(email_text)
        email_vector = vectorizer.transform([clean_email])
        
        prediction = model.predict(email_vector)[0]
        probability = model.predict_proba(email_vector)[0]
        
        # Get important features
        feature_names = vectorizer.get_feature_names_out()
        feature_values = email_vector.toarray()[0]
        
        important_features = []
        if feature_values.max() > 0:
            important_indices = np.where(feature_values > 0)[0]
            important_features = [(feature_names[i], feature_values[i]) 
                                 for i in important_indices]
            important_features.sort(key=lambda x: x[1], reverse=True)
            important_features = important_features[:5]
        
        is_spam = bool(prediction)
        result_text = '🚫 SPAM EMAIL' if is_spam else '✅ LEGITIMATE EMAIL'
        spam_prob = probability[1] * 100
        ham_prob = probability[0] * 100
        confidence = max(probability) * 100
        
        return render_template('index.html', 
                             result=result_text,
                             is_spam=is_spam,
                             spam_prob=f"{spam_prob:.2f}%",
                             ham_prob=f"{ham_prob:.2f}%",
                             confidence=f"{confidence:.2f}%",
                             features=[f[0] for f in important_features],
                             input_text=email_text,
                             input_length=len(email_text),
                             clean_length=len(clean_email))
    
    except Exception as e:
        print(f"Prediction error: {e}")
        return render_template('index.html', 
                             result=f"Error processing request: {str(e)}",
                             is_error=True)

@app.route('/retrain', methods=['POST'])
def retrain():
    """Retrain the model with current dataset"""
    try:
        global model, vectorizer
        model, vectorizer = train_model()
        return jsonify({
            'success': True,
            'message': 'Model retrained successfully!'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error retraining model: {str(e)}'
        }), 500

# ===============================
# Model Initialization
# ===============================
print("\n" + "="*60)
print("📧 SPAM EMAIL CLASSIFICATION SYSTEM")
print("="*60)
model, vectorizer = load_or_train_model()

if model and vectorizer:
    print("✅ Model is ready for predictions!")
    print("\n🌐 Starting web application...")
    print("   Open your browser and go to: http://127.0.0.1:5000")
    print("="*60 + "\n")
else:
    print("❌ Failed to initialize model. Check the error messages above.")

# ===============================
# Application Entry Point
# ===============================
if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)