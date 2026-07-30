import pickle
import re
import os
import numpy as np
from sentence_transformers import SentenceTransformer

# ----------------------------------
# LOAD DATA
# ----------------------------------
with open("models/ecommerce_chatbot.pkl", "rb") as f:
    data = pickle.load(f)

all_products = data["products"]
product_embeddings = np.asarray(data["product_embeddings"], dtype=np.float32)
intent_embeddings = np.asarray(data["intent_embeddings"], dtype=np.float32)
intent_map = data["intent_map"]

# ----------------------------------
# MODEL LOADING
# ----------------------------------
# If you've exported the model to ONNX (see export_to_onnx_in_colab.py) and
# dropped the folder at models/onnx_minilm, this loads it via onnxruntime —
# no torch import, no torch DLL, ever.
_ONNX_MODEL_DIR = os.path.join("models", "onnx_minilm")

if os.path.isdir(_ONNX_MODEL_DIR):
    model = SentenceTransformer(
        _ONNX_MODEL_DIR,
        backend="onnx",
        local_files_only=True,
    )
else:
    # Falls back to the normal (torch-backed) loading path. This will hit
    # the same blocked-DLL error until you either (a) get the Application
    # Control policy to allow torch_python.dll, or (b) produce the ONNX
    # export and place it at models/onnx_minilm.
    model = SentenceTransformer("all-MiniLM-L6-v2")


def _encode(text):
    """Encode text and always return a 1D numpy float32 vector."""
    emb = model.encode(text, convert_to_numpy=True)
    return np.asarray(emb, dtype=np.float32)


def _cos_sim(a, b):
    """Cosine similarity between a single vector `a` (d,) and matrix `b` (n, d)."""
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
    return b_norm @ a_norm


# ----------------------------------
# INTENT DETECTION
# ----------------------------------
def detect_intent(text):
    emb = _encode(text)
    scores = _cos_sim(emb, intent_embeddings)
    idx = int(np.argmax(scores))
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
    emb = _encode(text)
    scores = _cos_sim(emb, product_embeddings)
    top_k = min(top_k, len(scores))
    top_idx = np.argpartition(-scores, top_k - 1)[:top_k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]

    results = [all_products[i] for i in top_idx]

    if category:
        results = [p for p in results if p["category"] == category]

    return results

# ----------------------------------
# DEBUG / UI HELPER
# ----------------------------------
def get_all_product_names():
    return [p["product_name"] for p in all_products]
