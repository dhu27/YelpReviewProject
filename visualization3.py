import pandas as pd
import json
from textblob import TextBlob
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import ast
import logging
from tqdm import tqdm
import random


tqdm.pandas()

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Initialize transformer model with proper error handling
classifier = None
try:
    import torch
    from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
    
    # Check if CUDA is available
    device = 0 if torch.cuda.is_available() else -1
    logging.info(f"Using device: {'CUDA' if device == 0 else 'CPU'}")
    
    # Initialize model and tokenizer with error handling
    model_name = "j-hartmann/emotion-english-distilroberta-base"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        # Create pipeline with specific parameters
        classifier = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device,
            top_k=1,
            truncation=True,
            max_length=512
        )
        logging.info("Transformer model successfully initialized")
    except Exception as e:
        logging.error(f"Failed to load model or tokenizer: {e}")
        logging.error("Please check your internet connection and try again")
        classifier = None
except ImportError as e:
    logging.error(f"Failed to import required libraries: {e}")
    logging.error("Please ensure you have installed: transformers, torch, and tensorflow")
    logging.error("Try running: pip install transformers torch tensorflow")
except Exception as e:
    logging.error(f"Failed to initialize transformer model: {e}")
    logging.error("Tone classification will be skipped")

# Constants
BUSINESS_FILE = 'yelp_academic_dataset_business.json'
REVIEW_FILE = 'yelp_academic_dataset_review.json'
MAX_REVIEWS = 100000
SAMPLE_SIZE = 100000
TOP_CITIES = 20
TONE_SAMPLE_PROPORTION = 0.7  

# Load business data
logging.info("Loading business data...")
businesses = []
with open(BUSINESS_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        businesses.append(json.loads(line))
business_df = pd.DataFrame(businesses)

# Keep only restaurants and handle missing values
restaurants = business_df[business_df['categories'].str.contains('Restaurant', na=False)].copy()
restaurants = restaurants[['business_id', 'categories', 'attributes', 'city', 'state', 'latitude', 'longitude']]
restaurants['categories'] = restaurants['categories'].fillna('')
restaurants['attributes'] = restaurants['attributes'].fillna('{}')

# Load reviews using reservoir sampling
def reservoir_sample(file_path, k):
    """Randomly sample k lines from a large file using reservoir sampling."""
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

logging.info(f"Randomly sampling {MAX_REVIEWS} reviews from file...")
reviews = reservoir_sample(REVIEW_FILE, MAX_REVIEWS)
review_df = pd.DataFrame(reviews)

# Merge reviews with restaurant data
data = pd.merge(review_df, restaurants, on='business_id', how='inner')

# Feature columns with proper type handling
data['text'] = data['text'].astype(str)
data['categories'] = data['categories'].fillna('').astype(str)
data['bad_review'] = data['stars'] <= 2
data['review_length'] = data['text'].apply(lambda x: len(x.split()))
data['sentiment'] = data['text'].apply(lambda x: TextBlob(x).sentiment.polarity)

def extract_food_category_flags(cat_string):
    cat_string = cat_string.lower() if isinstance(cat_string, str) else ''
    return {
        'cat_fastfood': any(c in cat_string for c in ['fast food', 'burgers', 'fried chicken', 'drive-thru']),
        'cat_cafe_bakery': any(c in cat_string for c in ['coffee', 'tea', 'cafe', 'bakery', 'espresso']),
        'cat_asian_food': any(c in cat_string for c in ['sushi', 'japanese', 'thai', 'chinese', 'asian', 'vietnamese', 'ramen']),
        'cat_italian_pizza': any(c in cat_string for c in ['italian', 'pizza', 'pasta']),
        'cat_dessert_snack': any(c in cat_string for c in ['ice cream', 'dessert', 'frozen yogurt', 'cake', 'chocolate']),
        'cat_breakfast_brunch': any(c in cat_string for c in ['brunch', 'breakfast', 'diners']),
        'cat_healthy_clean': any(c in cat_string for c in ['healthy', 'salad', 'vegetarian', 'vegan', 'juice', 'smoothie'])
    }

def parse_dict_string(val):
    try:
        return ast.literal_eval(val) if isinstance(val, str) else val
    except:
        return {}

def process_features(df):
    df = df.copy()

    df = df[df['categories'].str.contains('restaurant|food|bakery|cafe|deli|tea|coffee|bar', case=False, na=False)].copy()
    category_flags = df['categories'].apply(extract_food_category_flags).apply(pd.Series)
    df['attributes'] = df['attributes'].apply(lambda x: x if isinstance(x, dict) else parse_dict_string(x))
    attr_df = df['attributes'].apply(pd.Series)
    binary_attrs = [
        'RestaurantsTakeOut', 'RestaurantsDelivery', 'OutdoorSeating', 'HasTV', 'GoodForKids',
        'RestaurantsGoodForGroups', 'RestaurantsTableService', 'DriveThru', 'HappyHour',
        'WheelchairAccessible', 'BusinessAcceptsCreditCards', 'ByAppointmentOnly'
    ]
    price_attr = 'RestaurantsPriceRange2'
    alcohol_attr = 'Alcohol'
    wifi_attr = 'WiFi'

    # Handle missing columns
    for attr in binary_attrs + [price_attr, alcohol_attr, wifi_attr]:
        if attr not in attr_df.columns:
            attr_df[attr] = None

    # Clean binary attrs
    for attr in binary_attrs:
        attr_df[attr] = attr_df[attr].astype(str).str.lower().isin(['true', '1', 'yes'])

    # Handle specific categoricals
    attr_df['price_range'] = pd.to_numeric(attr_df[price_attr], errors='coerce').fillna(0)
    attr_df['alcohol_none'] = attr_df[alcohol_attr].astype(str).str.contains('none', case=False, na=False)
    attr_df['alcohol_full'] = attr_df[alcohol_attr].astype(str).str.contains('full', case=False, na=False)
    attr_df['wifi_free'] = attr_df[wifi_attr].astype(str).str.contains('free', case=False, na=False)

    # Parse nested dict strings in Ambience and Parking
    attr_df['Ambience'] = attr_df['Ambience'].apply(parse_dict_string)
    attr_df['BusinessParking'] = attr_df['BusinessParking'].apply(parse_dict_string)
    ambience_flags = attr_df['Ambience'].apply(pd.Series).fillna(False).astype(bool)
    parking_flags = attr_df['BusinessParking'].apply(pd.Series).fillna(False).astype(bool)

    # Parse GoodForMeal if present
    attr_df['GoodForMeal'] = attr_df['GoodForMeal'].apply(parse_dict_string)
    meal_flags = attr_df['GoodForMeal'].apply(pd.Series).fillna(False).astype(bool)

    # Select final useful columns
    final_attrs = pd.concat([
        attr_df[binary_attrs + ['price_range', 'alcohol_none', 'alcohol_full', 'wifi_free']],
        ambience_flags.add_prefix('ambience_'),
        parking_flags.add_prefix('parking_'),
        meal_flags.add_prefix('meal_')
    ], axis=1)

    # Geospatial features
    geo_features = df[['latitude', 'longitude']].fillna(0)

    # Text-based simple features
    df['review_length'] = df['text'].apply(lambda x: len(str(x).split()))

    return pd.concat([
        df[['review_length']],
        geo_features,
        final_attrs,
        category_flags
    ], axis=1).fillna(0)

# Split data
logging.info("Splitting data into train and test sets...")
train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)

X_train = process_features(train_data)
X_test = process_features(test_data)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
y_train = train_data['bad_review']
y_test = test_data['bad_review']

# Model training
logging.info("Training Random Forest model...")
clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

# Evaluation
logging.info("Evaluating model...")
y_pred = clf.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Top 20 features
plt.figure(figsize=(12, 8))
importances = clf.feature_importances_
indices = np.argsort(importances)[-20:]
feature_names = X_train.columns[indices]

# Create a horizontal bar plot
plt.barh(range(len(indices)), importances[indices], align='center', 
         color='#52796F', alpha=0.8, edgecolor='#1A5276')
plt.yticks(range(len(indices)), feature_names, fontsize=10)
plt.xlabel("Feature Importance", fontsize=12, labelpad=10)
plt.title("Top 20 Features Influencing Review Ratings", fontsize=14, pad=20)

# Add value labels on the bars
for i, v in enumerate(importances[indices]):
    plt.text(v, i, f'{v:.3f}', va='center', fontsize=9)
plt.grid(axis='x', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.show()

# Tone analysis
if classifier:
    logging.info("Performing tone detection...")
    def safe_classify(text):
        try:
            if not isinstance(text, str) or len(text.strip()) == 0:
                logging.warning("Empty or non-string text")
                return 'error'
            
            result = classifier(text)
            
            # The emotion model returns a nested list with a single dict containing 'label' and 'score'
            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], list) and len(result[0]) > 0:
                    if isinstance(result[0][0], dict) and 'label' in result[0][0]:
                        return result[0][0]['label']
            
            return 'error'
            
        except Exception as e:
            logging.warning(f"Failed to classify emotion: {e}")
            return 'error'

    # Test the classifier on a single example -- testing purposes
    sample_text = "The food was absolutely terrible and the service was even worse."
    result = safe_classify(sample_text)
    logging.info(f"Sample classification result: {result}")

    bad_review_set = test_data[test_data['bad_review'] == True]
    sample_size = int(len(bad_review_set) * TONE_SAMPLE_PROPORTION)

    if sample_size == 0:
        logging.warning("No bad reviews available for tone sampling.")
        bad_reviews = pd.DataFrame(columns=test_data.columns)
    else:
        logging.info(f"Sampling {sample_size} bad reviews for tone analysis...")
        bad_reviews = bad_review_set.sample(sample_size, random_state=42).copy()
    
    # Add progress tracking
    class ToneTracker:
        def __init__(self):
            self.valid_tones = 0
            self.error_tones = 0
        
        def classify(self, text):
            result = safe_classify(text)
            if result == 'error':
                self.error_tones += 1
            else:
                self.valid_tones += 1
            return result
    
    tracker = ToneTracker()
    bad_reviews['tone'] = bad_reviews['text'].progress_apply(tracker.classify)
    logging.info(f"Valid tones: {tracker.valid_tones}, Error tones: {tracker.error_tones}")
    
    bad_reviews = bad_reviews[bad_reviews['tone'] != 'error'].copy()

    if len(bad_reviews) == 0:
        print("No valid tones found.")
    else:
        tone_counts = bad_reviews['tone'].value_counts()
        print("\nTone Distribution:")
        print(tone_counts)
        print("\nTotal reviews analyzed:", len(bad_reviews))

        # Plot tone distribution
        plt.figure(figsize=(12, 6))
        colors = ['#2E86C1', '#E74C3C', '#F1C40F', '#27AE60', '#8E44AD', '#D35400']
        tone_counts.plot(kind='bar', color=colors)
        plt.title('Distribution of Tones in Bad Reviews', fontsize=14, pad=20)
        plt.xlabel('Tone', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('tone_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Plot tone distribution by city
        plt.figure(figsize=(15, 8))
        city_tone_counts = bad_reviews.groupby(['city', 'tone']).size().unstack(fill_value=0)
        city_tone_counts.plot(kind='bar', stacked=True, color=colors)
        plt.title('Distribution of Tones in Bad Reviews by City', fontsize=14, pad=20)
        plt.xlabel('City', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.legend(title='Tone', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('tone_distribution_by_city.png', dpi=300, bbox_inches='tight')
        plt.close()

        # By star rating
        plt.figure(figsize=(12, 6))
        tone_by_stars = pd.crosstab(bad_reviews['stars'], bad_reviews['tone'])
        tone_by_stars.plot(kind='bar', stacked=True)
        plt.title("Tone Distribution by Star Rating")
        plt.ylabel("Number of Reviews")
        plt.xlabel("Star Rating")
        plt.legend(title="Tone", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()

        # Top city tone breakdown
        top_cities = bad_reviews['city'].value_counts().head(10).index
        city_tone_dist = pd.crosstab(
            bad_reviews[bad_reviews['city'].isin(top_cities)]['city'],
            bad_reviews[bad_reviews['city'].isin(top_cities)]['tone']
        )
        city_tone_dist.plot(kind='bar', stacked=True, figsize=(15, 6))
        plt.title("Tone Distribution by Top Cities")
        plt.ylabel("Number of Reviews")
        plt.xlabel("City")
        plt.xticks(rotation=45)
        plt.legend(title="Tone", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()

        # Top city tone breakdown as a heatmap
        plt.figure(figsize=(12, 8))
        normalized = city_tone_dist.div(city_tone_dist.sum(axis=1), axis=0)
        sns.heatmap(normalized, annot=True, cmap='coolwarm', fmt='.2f')
        plt.title("Heatmap of Tone Distribution by Top Cities", fontsize=14, pad=20)
        plt.xlabel("Tone", fontsize=12)
        plt.ylabel("City", fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

        # Tone diversity
        print("\nCities with highest tone diversity:")
        print(bad_reviews.groupby('city')['tone'].nunique().sort_values(ascending=False).head())

        print("\nStates with highest tone diversity:")
        print(bad_reviews.groupby('state')['tone'].nunique().sort_values(ascending=False).head())
else:
    print("Tone classification model not available. Install PyTorch or TensorFlow to enable it.")
