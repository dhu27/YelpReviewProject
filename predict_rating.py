import pandas as pd
import json
import logging
import random
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
from textblob import TextBlob
from scipy.sparse import hstack
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoTokenizer, AutoModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


tqdm.pandas()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

logging.info("Loading BERT model...")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")
model.eval()

def get_bert_embedding(text):
    try:
        with torch.no_grad():
            inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
            outputs = model(**inputs)
            hidden_states = outputs.last_hidden_state.squeeze(0)  # shape: (seq_len, 768)
            return hidden_states.mean(dim=0).numpy()  # mean pooling
    except Exception:
        return np.zeros(768)  # fallback in case of error


# --- Constants ---
BUSINESS_FILE = 'yelp_academic_dataset_business.json'
REVIEW_FILE = 'yelp_academic_dataset_review.json'
MAX_REVIEWS = 80000

#load business data
logging.info("Loading business data...")
businesses = []
with open(BUSINESS_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        businesses.append(json.loads(line))
business_df = pd.DataFrame(businesses)

# Filter to restaurants
restaurants = business_df[business_df['categories'].str.contains('Restaurant', na=False)].copy()
restaurants = restaurants[['business_id', 'categories', 'city', 'state']]

#load random sample of reviews
def reservoir_sample(file_path, k):
    sample = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < k:
                sample.append(json.loads(line))
            else:
                j = random.randint(0, i)
                if j < k:
                    sample[j] = json.loads(line)
    return sample

logging.info(f"Randomly sampling {MAX_REVIEWS} reviews...")
reviews = reservoir_sample(REVIEW_FILE, MAX_REVIEWS)
review_df = pd.DataFrame(reviews)

data = pd.merge(review_df, restaurants, on='business_id', how='inner')

data['text'] = data['text'].astype(str)
data['stars'] = data['stars'].astype(int)
data = data[data['stars'].isin([1, 2, 3, 4, 5])] 

# Create review_category column
def categorize_review(stars):
    if stars <= 2:
        return 'bad'
    elif stars == 3:
        return 'neutral'
    else:
        return 'good'

data['review_category'] = data['stars'].apply(categorize_review)

data['review_length'] = data['text'].apply(lambda x: len(str(x).split()))
data['sentiment'] = data['text'].apply(lambda x: TextBlob(x).sentiment.polarity)
data['subjectivity'] = data['text'].apply(lambda x: TextBlob(x).sentiment.subjectivity)

# Print distribution of review categories
logging.info("Review category distribution:")
print(data['review_category'].value_counts())

# Balance the dataset by sampling equal numbers from each category
min_class_size = data['review_category'].value_counts().min()
logging.info(f"Minimum class size: {min_class_size}")

# Balance the dataset by sampling the minimum class size from each class
balanced_data = data.groupby('review_category', group_keys=False).apply(lambda x: x.sample(n=min_class_size, random_state=42)).reset_index(drop=True)

logging.info("Generating BERT embeddings...")
tqdm.pandas()
balanced_data['bert_embedding'] = balanced_data['text'].progress_apply(get_bert_embedding)
X_bert = np.vstack(balanced_data['bert_embedding'].values)

X_extra = balanced_data[['review_length', 'sentiment', 'subjectivity']].values
scaler = StandardScaler()
X_extra_scaled = scaler.fit_transform(X_extra)  # scale review_length and sentiment
X_combined = np.hstack([X_bert, X_extra_scaled])  # shape: (n_samples, 768 + 3)

# Use review_category as the target variable instead of stars
y = balanced_data['review_category']
X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, random_state=42)

logging.info("Training model...")
model = LogisticRegression(
    solver='lbfgs',  
    max_iter=1000,
    n_jobs=-1,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
logging.info("Evaluating model...")
print("Model Evaluation:")
print(f"Accuracy: {model.score(X_test, y_test):.4f}")
print(f"Number of features: {X_combined.shape[1]}")
print(f"Number of reviews: {len(data)}")
print(f"Number of restaurants: {len(restaurants)}")
print(f"Number of reviews in test set: {len(y_test)}")
print(f"Number of reviews in training set: {len(y_train)}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
