import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import (
    extract_text_from_pdf,
    extract_text_from_docx,
    clean_text,
    resume_gap_analysis,
    generate_improved_summary
)

st.set_page_config(page_title="Smart Resume Screening System")

st.title("📄 Smart Resume Screening & Resume Optimization System")

st.write("Upload a job description and resumes to analyze match percentage and improve resumes.")

# Job Description Input
job_desc = st.text_area("Paste Job Description Here")

# Resume Upload
uploaded_files = st.file_uploader(
    "Upload Resumes (PDF or DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

if st.button("Analyze Resumes"):

    if not job_desc or not uploaded_files:
        st.warning("Please upload job description and resumes.")
        st.stop()

    resumes = []
    resume_names = []

    for file in uploaded_files:
        if file.name.endswith(".pdf"):
            text = extract_text_from_pdf(file)
        else:
            text = extract_text_from_docx(file)

        resumes.append(clean_text(text))
        resume_names.append(file.name)

    job_desc_cleaned = clean_text(job_desc)

    # -------- MATCH PERCENTAGE --------
    documents = [job_desc_cleaned] + resumes
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)

    similarity_scores = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:]
    ).flatten()

    results = pd.DataFrame({
        "Resume": resume_names,
        "Match Percentage (%)": (similarity_scores * 100).round(2)
    }).sort_values(by="Match Percentage (%)", ascending=False)

    st.subheader("📊 Resume Match Percentage")
    st.dataframe(results, use_container_width=True)

    # -------- RESUME IMPROVEMENT --------
    st.subheader("📌 Resume Gap Analysis & Improvement")

    for i, resume_text in enumerate(resumes):
        matched, missing = resume_gap_analysis(job_desc_cleaned, resume_text)

        st.markdown(f"### 📄 {resume_names[i]}")
        st.write("✅ **Matched Skills:**", ", ".join(matched) if matched else "None")
        st.write("❌ **Missing Skills:**", ", ".join(missing) if missing else "None")

        improved_summary = generate_improved_summary(matched, missing)

        st.markdown("📝 **Optimized Resume Summary:**")
        st.info(improved_summary)

    st.success("Analysis & Resume Optimization Complete!")
