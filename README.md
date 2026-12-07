# CodeAlpha FAQ Chatbot

A Streamlit FAQ chatbot that uses text preprocessing, TF-IDF vectorization and cosine similarity to retrieve the closest matching answer from a small FAQ knowledge base about the CodeAlpha AI internship.

## Features
- 20 sample FAQs and answers
- Text cleaning and preprocessing
- TF-IDF feature extraction
- Cosine-similarity matching
- Chat-style interface
- Similarity score and matched FAQ shown for transparency
- Fallback response when no close FAQ is found

## Run locally
1. Install Python 3.10 or newer.
2. Open this folder in VS Code.
3. Create and activate a virtual environment (optional but recommended).
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Start the app:
   ```bash
   streamlit run app.py
   ```

## Technologies
Python, Streamlit, scikit-learn, TF-IDF, cosine similarity.

## Note
This is a retrieval-based FAQ chatbot, not a generative AI chatbot. Its answers are selected from the included FAQ dataset.
