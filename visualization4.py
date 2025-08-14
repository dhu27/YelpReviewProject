import pandas as pd
import json
import logging
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Open the file
logging.info("Loading business data...")
with open("yelp_academic_dataset_business.json", "r") as data_file:
    data = []
    for line in data_file:
        data.append(json.loads(line))

# Convert to DataFrame
business_df = pd.DataFrame(data)

# Review Data
logging.info("Loading review data...")
with open("yelp_academic_dataset_review.json", "r") as data_file:
    data = []
    for line in data_file:
        data.append(json.loads(line))

review_data = pd.DataFrame(data)

# Define your food-related keywords (all lowercase for matching)
food_keywords = [
    "restaurant", "food", "cafe", "coffee", "tea", "bar", "pub", "deli",
    "grill", "bistro", "bakery", "dessert", "bbq", "buffet", "pizza", "burger",
    "sandwich", "sushi", "ramen", "noodle", "chinese","taco", "mexican", "chinese",
    "japanese", "thai", "indian", "korean", "mediterranean", "seafood",
    "ice cream", "frozen yogurt", "smoothie", "juice", "brunch", "snack"
]

# Convert to lowercase and drop NaNs first
logging.info("Processing business categories...")
business_df['categories'] = business_df['categories'].fillna('').str.lower()

# Keep rows where any keyword appears in the categories string
food_business_df = business_df[
    business_df['categories'].str.contains('|'.join(food_keywords))
]

logging.info("Filtering reviews for food businesses...")
restaurant_review_data = review_data[review_data['business_id'].isin(food_business_df['business_id'])]

# Filter reviews for bad reviews
logging.info("Filtering for bad reviews...")
bad_reviews = restaurant_review_data[restaurant_review_data['stars'] < 3].copy()

# complaint keywords gotten from Chat
complaint_keywords = {
    "bad food": [
        "bad food", "gross", "tasteless", "disgusting", "bland", "spoiled", "rotten", 
        "overcooked", "undercooked", "burnt", "soggy", "stale", "inedible", "weird taste", 
        "off taste", "funny taste", "nasty", "terrible food", "food poisoning", 
        "made me sick", "vomit", "threw up", "hair in my food", "dirty food", "oily", 
        "greasy", "dry chicken", "rubbery", "flavorless"
    ],
    
    "poor service": [
        "poor service", "no service", "ignored", "slow service", "waited forever", 
        "never checked", "inattentive", "no refills", "never came back", "bad waiter", 
        "bad waitress", "forgot about us", "disorganized", "didn't seem to care", 
        "not paying attention", "nobody helped", "had to flag down", "neglected", 
        "service was awful"
    ],
    
    "long wait time": [
        "long wait", "waited too long", "took forever", "slow", "over an hour", 
        "delayed", "waited 30 minutes", "not seated", "food took forever", "kitchen backed up", 
        "waited ages", "had to wait", "wait time was ridiculous", "long delay"
    ],
    
    "dirty environment": [
        "dirty", "filthy", "unsanitary", "gross bathroom", "bugs", "flies", "cockroaches", 
        "mold", "smelled bad", "stinky", "weird smell", "unhygienic", "sticky floor", 
        "sticky table", "trash everywhere", "disgusting place", "messy", "unclean"
    ],
    
    "wrong order": [
        "wrong order", "messed up my order", "gave me the wrong thing", "got my order wrong", 
        "forgot my item", "left something out", "not what I ordered", "missing item", 
        "incorrect item", "order was wrong", "food was mixed up", "screwed up the order"
    ],
    
    "rude staff": [
        "rude", "attitude", "snobby", "disrespectful", "mean", "condescending", "unfriendly", 
        "yelled at", "argued with me", "bad attitude", "dismissive", "unprofessional", 
        "sarcastic", "talked back", "hostile", "nasty", "rolled their eyes", 
        "gave me a look", "cold staff", "staff was rude"
    ],
    
    "high prices": [
        "overpriced", "too expensive", "not worth it", "rip off", "pricey", 
        "felt ripped off", "unreasonable price", "bill was insane", "expensive and bad", 
        "cost too much", "way too much", "outrageous prices", "not worth the money"
    ],
    
    "small portions": [
        "small portions", "tiny portion", "not enough food", "barely any food", 
        "portion was a joke", "child-sized", "left hungry", "skimpy", "portion too small", 
        "not filling", "hardly anything", "sparse serving"
    ],
    
    "cold food": [
        "cold food", "served cold", "not hot", "barely warm", "lukewarm", "should be hot", 
        "food arrived cold", "cold fries", "cold burger", "cold pizza", "chilly", 
        "cold soup", "not heated"
    ],
    
    "order never arrived": [
        "never got my food", "never arrived", "order didn't show up", "missing delivery", 
        "food didn't come", "never delivered", "still waiting", "no one brought it", 
        "order was lost", "they forgot us", "never received", "left us hanging", 
        "no show", "nothing came", "no delivery", "order vanished"
    ]
}

import re
# brute force approach 
def find_complaints(text):
    if pd.isnull(text):
        return []
    complaints = []
    text = text.lower()
    for category, keywords in complaint_keywords.items():
        for kw in keywords:
            if kw in text:  # ✅ simpler and works for phrases
                complaints.append(category)
                break  # break inner loop, not outer one
    return complaints

logging.info("Analyzing complaints in reviews...")
bad_reviews['complaints'] = bad_reviews['text'].apply(find_complaints)

all_complaints = bad_reviews['complaints'].explode().dropna()
complaint_counts = Counter(all_complaints)
logging.info("Complaint analysis complete. Most common complaints:")
print(complaint_counts.most_common())

complaints = [
    ('Bad Food', 248013), ('Rude Staff', 195814), ('Long Wait Times', 104169),
    ('High Prices', 63061), ('Poor Service', 59577), ('Dirty Environment', 57703),
    ('Cold Food', 21383), ('Order Never Arrived', 12662), ('Wrong Order', 10384), ('Small Portions', 9569)
] 

# Unpack
labels, counts = zip(*complaints)

# Gradient color (dark to light)
colors = sns.color_palette("Blues", len(counts))[::-1]

# Plot
logging.info("Creating visualization...")
plt.figure(figsize=(10, 6))
bars = plt.barh(labels, counts, color=colors)
plt.xlabel("Number of Complaints")
plt.title("Most Common Complaints in Poor Yelp Reviews")
plt.gca().invert_yaxis()  # Top complaint first
plt.tight_layout()
plt.show()
