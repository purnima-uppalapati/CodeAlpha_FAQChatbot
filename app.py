import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="FAQ Assistant", page_icon="🤖", layout="centered")
st.title("🤖 FAQ Assistant")
st.caption("Ask a question and I'll find the closest matching FAQ.")

FAQS = [
    ("What is CodeAlpha?", "CodeAlpha is a software development company that offers internship opportunities and practical project experience."),
    ("How many tasks should I complete?", "According to the internship instructions, complete any two or three tasks from the four tasks listed for your domain."),
    ("What are the AI internship tasks?", "The listed AI tasks are Language Translation Tool, FAQ Chatbot, Music Generation with AI, and Object Detection and Tracking."),
    ("How do I submit my projects?", "Upload your complete source code to GitHub, share a LinkedIn video explanation with the repository link, and submit the completed task through the internship submission form."),
    ("What should I name my GitHub repository?", "Use the format CodeAlpha_ProjectName. For example: CodeAlpha_FAQChatbot."),
    ("Do I need to post on LinkedIn?", "Yes. Share your internship status on LinkedIn tagging @CodeAlpha, and post a video explanation of your project with its GitHub repository link."),
    ("Where can I find the submission form?", "The internship instructions say the submission form will be shared in your respective WhatsApp group."),
    ("What is a language translation tool?", "It is an application that accepts text, lets the user select source and target languages, sends the text to a translation service, and displays the translated result."),
    ("What is an FAQ chatbot?", "An FAQ chatbot matches a user's question to a stored frequently asked question and displays the answer that best matches it."),
    ("What is NLP?", "Natural Language Processing (NLP) is a field of AI that helps computers process and understand human language."),
    ("What is TF-IDF?", "TF-IDF stands for Term Frequency–Inverse Document Frequency. It converts text into numerical features based on how important words are in a document."),
    ("What is cosine similarity?", "Cosine similarity measures how similar two vectors are by comparing the angle between them. It can help identify the FAQ most similar to a user's question."),
    ("What is Streamlit?", "Streamlit is a Python framework for quickly building interactive web applications, especially for data and machine-learning projects."),
    ("What is Python?", "Python is a high-level programming language known for readable syntax and a large ecosystem of libraries."),
    ("Can I use a pre-trained model for object detection?", "Yes. The internship instructions mention using a pre-trained model such as YOLO or Faster R-CNN for object detection."),
    ("What is music generation with AI?", "It involves training a model on music data, learning note patterns, and generating new music sequences that can be saved as MIDI or audio."),
    ("What is object tracking?", "Object tracking follows detected objects across video frames and can assign tracking IDs to them."),
    ("What are the internship completion criteria?", "The instructions state that a minimum of two or three tasks must be completed; submitting only one task is considered incomplete."),
    ("What are the internship perks?", "The overview lists an offer letter, completion certificate, unique ID certificate, possible letter of recommendation, job opportunities or placement support, and resume-building support."),
    ("How can I contact CodeAlpha?", "The PDF lists the website www.codealpha.tech and the email addresses services@codealpha.tech and services.codealpha@gmail.com.")
]

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

questions = [item[0] for item in FAQS]
answers = [item[1] for item in FAQS]
vectorizer = TfidfVectorizer(preprocessor=clean_text, stop_words="english")
faq_matrix = vectorizer.fit_transform(questions)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! Ask me anything about the CodeAlpha AI internship."}
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_question = st.chat_input("Type your question here...")
if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    query_vector = vectorizer.transform([user_question])
    scores = cosine_similarity(query_vector, faq_matrix)[0]
    best_index = scores.argmax()
    best_score = float(scores[best_index])

    if best_score >= 0.12:
        response = answers[best_index]
        matched_question = questions[best_index]
        response += f"\n\n_Matched FAQ: {matched_question} (similarity: {best_score:.2f})_"
    else:
        response = "Sorry, I couldn't find a close answer in my FAQ database. Please try rephrasing your question."

    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()

with st.sidebar:
    st.subheader("About this chatbot")
    st.write("This chatbot uses TF-IDF vectorization and cosine similarity to match questions with a small FAQ knowledge base.")
    st.write(f"**FAQs available:** {len(FAQS)}")
    if st.button("Clear chat"):
        st.session_state.messages = [
            {"role": "assistant", "content": "Chat cleared. What would you like to know?"}
        ]
        st.rerun()
