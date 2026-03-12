import pickle
import re
import torch
from sentence_transformers import SentenceTransformer, util

# ----------------------------------
# LOAD DATA
# ----------------------------------
with open("models/ecommerce_chatbot.pkl", "rb") as f:
    data = pickle.load(f)

all_products = data["products"]
product_embeddings = data["product_embeddings"]
intent_embeddings = data["intent_embeddings"]
intent_map = data["intent_map"]

model = SentenceTransformer("all-MiniLM-L6-v2")

# ----------------------------------
# INTENT DETECTION
# ----------------------------------
def detect_intent(text):
    emb = model.encode(text, convert_to_tensor=True)
    scores = util.cos_sim(emb, intent_embeddings)[0]
    idx = torch.argmax(scores).item()
    return intent_map[idx]

# ----------------------------------
# EXACT PRODUCT MATCH (HIGHEST PRIORITY)
# ----------------------------------
def exact_product_match(text):
    text = text.lower()
    for p in all_products:
        if p["product_name"].lower() in text:
            return [p]
    return []

# ----------------------------------
# CATEGORY FROM INTENT
# ----------------------------------
def category_from_intent(intent):
    intent = intent.lower()
    if "mobile" in intent:
        return "Mobile"
    if "laptop" in intent:
        return "Laptop"
    if "tv" in intent:
        return "TV"
    if "headphone" in intent:
        return "Headphones"
    if "refrigerator" in intent:
        return "Refrigerator"
    if "watch" in intent:
        return "Smartwatch"
    return None

# ----------------------------------
# CATEGORY + BRAND + PRICE PARSER (SINGLE SOURCE OF TRUTH)
# ----------------------------------
KNOWN_BRANDS = [
    "apple", "samsung", "oneplus", "xiaomi", "redmi", "realme",
    "sony", "lg", "mi", "oppo", "vivo", "iqoo", "motorola"
]

def parse_query(text):
    text = text.lower()

    # -------- CATEGORY --------
    category = None
    if any(k in text for k in ["mobile", "phone"]):
        category = "Mobile"
    elif "laptop" in text:
        category = "Laptop"
    elif "tv" in text or "television" in text:
        category = "TV"
    elif any(k in text for k in ["headphone", "headphones", "earphone", "earphones"]):
        category = "Headphones"
    elif "refrigerator" in text or "fridge" in text:
        category = "Refrigerator"
    elif "watch" in text or "smartwatch" in text:
        category = "Smartwatch"

    # -------- BRAND --------
    brand = None
    for b in KNOWN_BRANDS:
        if b in text:
            brand = b.capitalize()
            break

    # -------- PRICE --------
    numbers = list(map(int, re.findall(r"\d+", text)))
    min_price = max_price = None

    if "above" in text or "over" in text or "more than" in text:
        if numbers:
            min_price = numbers[0]
    elif "below" in text or "under" in text or "less than" in text:
        if numbers:
            max_price = numbers[0]
    elif "between" in text and len(numbers) >= 2:
        min_price, max_price = numbers[0], numbers[1]

    return category, brand, min_price, max_price

# ----------------------------------
# STRICT FILTERING (NO SEMANTIC LEAK)
# ----------------------------------
def filter_products(category=None, brand=None, min_price=None, max_price=None):
    results = []

    for p in all_products:
        if category and p["category"] != category:
            continue
        if brand and p["brand"].lower() != brand.lower():
            continue
        if min_price is not None and p["price"] < min_price:
            continue
        if max_price is not None and p["price"] > max_price:
            continue
        results.append(p)

    return results

# ----------------------------------
# CATEGORY-SAFE SEMANTIC SEARCH (LAST RESORT)
# ----------------------------------
def semantic_search(text, category=None, top_k=10):
    emb = model.encode(text, convert_to_tensor=True)
    scores = util.cos_sim(emb, product_embeddings)[0]
    top = torch.topk(scores, k=top_k)

    results = [all_products[i] for i in top.indices]

    if category:
        results = [p for p in results if p["category"] == category]

    return results

# ----------------------------------
# DEBUG / UI HELPER
# ----------------------------------
def get_all_product_names():
    return [p["product_name"] for p in all_products]
