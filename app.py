import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="C++ RAG Chatbot", page_icon="🤖")
st.title("💭 C++ RAG Chatbot")
st.write("Ask any question related to C++ introduction.")

# Load environment variables
load_dotenv()

# -----------------------------
# Load and split document manually
# -----------------------------
with open("C++_Introduction.txt", "r", encoding="utf-8") as f:
    text_data = f.read()

# Simple chunking function
def split_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

chunks = split_text(text_data)

# -----------------------------
# Create embeddings
# -----------------------------
st.write("⏳ Creating embeddings...")
model = SentenceTransformer('all-miniLM-L6-v2')
embeddings = model.encode(chunks, convert_to_numpy=True)

# Build FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# -----------------------------
# Query
# -----------------------------
query = st.text_input("Enter your question about C++:")

if query:
    query_vec = model.encode([query], convert_to_numpy=True)
    D, I = index.search(query_vec, k=3)  # top 3 results

    st.subheader("📗 Retrieved Context")
    for rank, idx in enumerate(I[0]):
        st.markdown(f"**Result {rank+1}:**")
        st.write(chunks[idx])