from fastapi import FastAPI
from pydantic import BaseModel
from app.utils import (
    detect_intent,
    exact_product_match,
    parse_query,
    category_from_intent,
    filter_products,
    semantic_search
)

app = FastAPI(title="E-Commerce Chatbot API")

class Query(BaseModel):
    text: str


def format_products(products):
    return [
        f"Product Name: {p['product_name']} | "
        f"Brand: {p['brand']} | "
        f"Category: {p['category']} | "
        f"Price: ₹{p['price']} | "
        f"Rating: {p['rating']} | "
        f"Description: {p['description']}"
        for p in products
    ]


def chatbot_response(text: str):
    intent = detect_intent(text)

    # 1️⃣ Exact product match
    exact = exact_product_match(text)
    if exact:
        return exact, intent

    # 2️⃣ Parse query
    category, brand, min_price, max_price = parse_query(text)

    # 3️⃣ STRICT category filtering
    if category:
        results = filter_products(
            category=category,
            brand=brand,
            min_price=min_price,
            max_price=max_price
        )
        if results:
            return results, intent   # ✅ only return if found

    # 4️⃣ Intent-based fallback
    intent_category = category_from_intent(intent)
    if intent_category:
        results = filter_products(category=intent_category)
        if results:
            return results, intent

    # 5️⃣ Semantic search (LAST)
    results = semantic_search(text)
    return results, intent


@app.post("/chat")
def chat(query: Query):
    products, intent = chatbot_response(query.text.strip())

    if not products:
        return {
            "intent": intent,
            "response": ["Sorry, no matching products found 😕"]
        }

    return {
        "intent": intent,
        "response": format_products(products[:5])
    }
