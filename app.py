# app.py
import streamlit as st
import re
import pickle

# -----------------------------
# Simple tokenizer / cleaner
# -----------------------------
def simple_clean(text):
    """
    Cleans text by:
    - Converting to lowercase
    - Removing non-alphabetic characters
    - Tokenizing by splitting on spaces
    """
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)  # keep only letters and spaces
    tokens = text.split()                  # simple tokenizer
    return " ".join(tokens)

# -----------------------------
# Load model & vectorizer
# -----------------------------
with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("📩 Spam Message Classifier")
st.write("Enter a message below to check if it's spam or not.")

msg = st.text_area("Message")

if st.button("Predict"):
    if not msg.strip():
        st.warning("Please enter a message!")
    else:
        cleaned = simple_clean(msg)
        vectorized = vectorizer.transform([cleaned])
        pred = model.predict(vectorized)[0]
        output = "🚨 SPAM" if pred == 1 else "✔️ NOT SPAM"
        st.subheader(output)