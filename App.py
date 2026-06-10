# Citation - code implementation is inspired by:
# https://github.com/UKPLab/sentence-transformers
import sys
import asyncio
import streamlit as st  # Import Streamlit
from sentence_transformers import SentenceTransformer, util  # Proper import

if sys.platform.startswith('win'):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Load the model
model = SentenceTransformer('all-MiniLM-L6-v2')

st.title("Short Answer Scoring System")

ref = st.text_area("Enter Reference Answer")
stu = st.text_area("Enter Student Answer")

if st.button("Score Answer"):
    try:
        emb1 = model.encode(ref, convert_to_tensor=True)
        emb2 = model.encode(stu, convert_to_tensor=True)
        score = util.pytorch_cos_sim(emb1, emb2).item()
        grade = round(score * 10, 2)
        st.write(f"Cosine Similarity: {score:.4f}")
        st.success(f"Predicted Score: {grade}/10")
    except Exception as e:
        st.error(f"Error calculating score: {str(e)}")