import streamlit as st
import spacy
import joblib
import numpy as np
import pandas as pd
from spacy import displacy

try:
    model = joblib.load('news_classifier_model.pkl')
    nlp = spacy.load("en_core_web_lg")
except FileNotFoundError:
    st.error("Model file not found! Run the notebook training cell first.")

# --- Page Config ---
st.set_page_config(page_title="AI News Fact-Checker", page_icon="📰", layout="wide")

# --- Load Assets ---
@st.cache_resource
def load_assets():
    # Load Spacy model for vectors and NER
    nlp = spacy.load("en_core_web_lg")
    # Load the pre-trained Scikit-Learn model
    model = joblib.load('news_classifier_model.pkl')
    return nlp, model

# --- App Logic ---
try:
    nlp, model = load_assets()

    st.title("📰 AI News Fact-Checker")
    st.markdown("""
    Detect **Fake News** using Spacy Embeddings and Machine Learning. 
    This tool analyzes the semantic "fingerprint" of the text to determine its authenticity.
    """)

    # Sidebar
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3208/3208035.png", width=100)
    st.sidebar.header("About the AI")
    st.sidebar.info("This model uses **K-Nearest Neighbors** trained on the Large Spacy Word Vector space (300 dimensions).")

    # Main Input
    user_text = st.text_area("Paste the news article text here:", height=250, placeholder="Type or paste text...")

    if st.button("Analyze Content"):
        if user_text.strip() == "":
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing semantics and entities..."):
                # 1. Processing with Spacy
                doc = nlp(user_text)
                vector = doc.vector.reshape(1, -1)
                
                # 2. Prediction
                prediction = model.predict(vector)[0]
                # Get probabilities if the model supports it (KNN does)
                probs = model.predict_proba(vector)[0]
                
                # 3. Display Results
                col1, col2 = st.columns([1, 1])

                with col1:
                    st.subheader("Verdict")
                    if prediction == 1: # Real
                        st.success("### ✅ Likely REAL News")
                        confidence = probs[1]
                    else: # Fake
                        st.error("### 🚨 Likely FAKE News")
                        confidence = probs[0]
                    
                    st.metric(label="AI Confidence", value=f"{confidence*100:.2f}%")
                    st.progress(confidence)

                with col2:
                    st.subheader("Linguistic Entities")
                    st.write("The AI identified these key entities in your text:")
                    # Innovative part: Highlight Entities using Displacy
                    ent_html = displacy.render(doc, style="ent", jupyter=False)
                    # Display the HTML in Streamlit
                    st.markdown(ent_html, unsafe_allow_html=True)

                # 4. Statistical Breakdown
                st.markdown("---")
                with st.expander("See Semantic Details"):
                    st.write("Raw Vector Sample (First 10 dimensions):")
                    st.line_chart(vector[0][:50])
                    st.write(f"**Total Word Count:** {len(doc)}")
                    st.write(f"**Unique Entities Found:** {len(doc.ents)}")

except Exception as e:
    st.error(f"Setup Error: {e}")
    st.info("Make sure you have installed: `pip install streamlit spacy joblib` and downloaded the model: `python -m spacy download en_core_web_lg`")