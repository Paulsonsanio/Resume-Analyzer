
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2

st.set_page_config(page_title="AI Resume Ranker", layout="wide")
st.title("🧠 AI-Powered Resume Ranker")
st.write("Upload a job description and multiple resumes (PDF). The app will rank resumes based on how well they match the job description using TF-IDF and cosine similarity.")

# Upload job description
st.header("📄 Upload Job Description")
job_description_file = st.file_uploader("Upload a job description (.txt or .pdf)", type=["txt", "pdf"])

# Upload resumes
st.header("📂 Upload Resumes")
resume_files = st.file_uploader("Upload one or more resumes (PDF)", type=["pdf"], accept_multiple_files=True)

def read_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def read_txt(file):
    return file.read().decode("utf-8")

if job_description_file and resume_files:
    with st.spinner("Processing..."):
        # Extract job description text
        if job_description_file.name.endswith(".pdf"):
            job_text = read_pdf(job_description_file)
        else:
            job_text = read_txt(job_description_file)

        # Extract resume texts
        resume_texts = []
        resume_names = []

        for resume_file in resume_files:
            resume_names.append(resume_file.name)
            resume_text = read_pdf(resume_file)
            resume_texts.append(resume_text)

        # Vectorize using TF-IDF
        docs = [job_text] + resume_texts
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(docs)

        # Compute similarity
        job_vec = tfidf_matrix[0:1]
        resume_vecs = tfidf_matrix[1:]
        similarities = cosine_similarity(job_vec, resume_vecs).flatten()

        # Rank and display
        ranked = sorted(zip(resume_names, similarities), key=lambda x: x[1], reverse=True)
        st.subheader("🏆 Ranked Resumes")
        for i, (name, score) in enumerate(ranked, 1):
            st.markdown(f"**{i}. {name}** — Similarity Score: `{score:.2f}`")
