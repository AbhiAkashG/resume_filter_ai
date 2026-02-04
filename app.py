import streamlit as st
import pdfplumber
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download stopwords (only first time)
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

SKILLS = [
    "python",
    "machine learning",
    "data science",
    "sql",
    "pandas",
    "numpy",
    "deep learning",
    "statistics"
]

# ------------------ FUNCTIONS ------------------

def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z ]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

def calculate_similarity(job_desc, resumes):
    documents = [job_desc] + resumes
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)
    scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    return scores

def extract_matched_skills(resume_text):
    matched = []
    for skill in SKILLS:
        if skill in resume_text:
            matched.append(skill)
    return matched

# ------------------ STREAMLIT UI ------------------

st.title("AI Resume Filtering System")
st.write("Upload resumes and compare them with a Job Description")

job_description = st.text_area("Enter Job Description")

uploaded_files = st.file_uploader(
    "Upload Resumes (PDF only)",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Rank Resumes"):
    if not job_description or not uploaded_files:
        st.warning("Please enter job description and upload resumes.")
    else:
        cleaned_jd = clean_text(job_description)
        resume_texts = []
resume_names = []
resume_skills = []

for file in uploaded_files:
    text = extract_text_from_pdf(file)
    cleaned_text = clean_text(text)

    resume_texts.append(cleaned_text)
    resume_names.append(file.name)
    resume_skills.append(extract_matched_skills(cleaned_text))


scores = calculate_similarity(cleaned_jd, resume_texts)

results = sorted(
    zip(resume_names, scores),
    key=lambda x: x[1],
    reverse=True
)

st.subheader("Resume Ranking Results")
for i, (name, score) in enumerate(results, start=1):
    index = resume_names.index(name)
    skills = resume_skills[index]

    st.write(f"**{i}. {name}**")
    st.write(f"Match Score: `{score:.2f}`")
    st.write(f"Matched Skills: {', '.join(skills) if skills else 'None'}")
    st.write("---")