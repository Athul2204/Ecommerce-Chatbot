import streamlit as st
import requests

st.title("🤖 E-Commerce Chatbot")

API_URL = "http://127.0.0.1:8000/chat"

user_input = st.text_input("You:")

if st.button("Send") and user_input:
    payload = {"text": user_input}
    res = requests.post(API_URL, json=payload).json()

    st.markdown(f"**Intent:** {res['intent']}")
    for r in res["response"]:
        st.write(r)
