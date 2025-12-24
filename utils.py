import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import PyPDF2
import docx
from sklearn.feature_extraction.text import CountVectorizer

nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def extract_text_from_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text


def extract_text_from_docx(file):
    doc = docx.Document(file)
    return " ".join([para.text for para in doc.paragraphs])


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)


def extract_keywords(text, top_n=20):
    vectorizer = CountVectorizer(stop_words='english')
    X = vectorizer.fit_transform([text])
    keywords = vectorizer.get_feature_names_out()
    return set(keywords[:top_n])


def resume_gap_analysis(job_text, resume_text):
    job_keywords = extract_keywords(job_text)
    resume_keywords = extract_keywords(resume_text)

    matched_skills = job_keywords.intersection(resume_keywords)
    missing_skills = job_keywords.difference(resume_keywords)

    return list(matched_skills), list(missing_skills)


def generate_improved_summary(matched, missing):
    summary = "Experienced professional with expertise in "

    if matched:
        summary += ", ".join(matched)
    else:
        summary += "relevant technical skills"

    if missing:
        summary += ". Actively developing skills in "
        summary += ", ".join(missing)

    summary += "."

    return summary
