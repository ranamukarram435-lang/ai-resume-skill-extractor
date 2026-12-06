import re
from io import BytesIO
from PyPDF2 import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Curated technical skills & tools database
SKILLS_DB = [
    # Programming Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "c", "go", "rust",
    "php", "ruby", "swift", "kotlin", "r", "matlab", "scala", "sql", "bash",
    # AI / ML / Data Science
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "scikit-learn", "tensorflow", "pytorch", "keras",
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
    "spacy", "nltk", "hugging face", "transformers", "sentence-transformers",
    "langchain", "llm", "generative ai", "rag", "opencv", "xgboost", "lightgbm",
    "data analysis", "data visualization", "feature engineering", "statistics",
    # Web & Backend
    "html", "css", "react", "angular", "vue", "node.js", "express", "next.js",
    "django", "flask", "fastapi", "streamlit", "rest api", "graphql", "tailwind",
    # Databases & Big Data
    "mysql", "postgresql", "mongodb", "sqlite", "redis", "firebase",
    "oracle", "snowflake", "spark", "hadoop", "kafka", "elasticsearch",
    # Cloud, DevOps & Tools
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "git",
    "github", "gitlab", "ci/cd", "jenkins", "linux", "terraform", "mlops",
    "power bi", "tableau", "excel", "jira", "figma", "vs code", "jupyter"
]

DEGREE_PATTERNS = [
    r"\b(?:ph\.?d|doctorate)\b",
    r"\b(?:m\.?s\.?|m\.?sc\.?|m\.?tech|m\.?e\.?|mba|master(?:'s)?(?:\s+of\s+[a-z\s]+)?)\b",
    r"\b(?:b\.?s\.?|b\.?sc\.?|b\.?tech|b\.?e\.?|b\.?c\.?a|bachelor(?:'s)?(?:\s+of\s+[a-z\s]+)?)\b",
    r"\b(?:associate(?:'s)?\s+degree|diploma\s+in\s+[a-z\s]+)\b",
]


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    text = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text.append(page_text)
    return "\n".join(text)


def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = Document(BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                paragraphs.append(row_text)
    return "\n".join(paragraphs)


def extract_resume_text(filename: str, file_bytes: bytes) -> str:
    lower_name = filename.lower()
    if lower_name.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif lower_name.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    raise ValueError("Unsupported file format. Please upload a PDF or DOCX file.")


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\+\#\.\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_skills(text: str) -> list[str]:
    clean = preprocess_text(text)
    found = []
    for skill in SKILLS_DB:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, clean):
            found.append(skill)
    return sorted(set(found))


def extract_degrees(text: str) -> list[str]:
    degrees = []
    for pattern in DEGREE_PATTERNS:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        for m in matches:
            cleaned = re.sub(r"\s+", " ", m).strip()
            if len(cleaned) >= 2:
                degrees.append(cleaned)
    # Remove duplicates while preserving order
    seen = set()
    unique_degrees = []
    for d in degrees:
        key = d.lower()
        if key not in seen:
            seen.add(key)
            unique_degrees.append(d)
    return unique_degrees


def extract_experience_years(text: str) -> float:
    patterns = [
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?",
        r"experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
    ]
    years = []
    for pattern in patterns:
        for match in re.findall(pattern, text, flags=re.IGNORECASE):
            val = float(match)
            if 0 < val <= 40:
                years.append(val)
    return max(years) if years else 0.0


def analyze_resume(resume_text: str, job_description: str) -> dict:
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(job_description)

    matched_skills = sorted(set(resume_skills) & set(jd_skills))
    missing_skills = sorted(set(jd_skills) - set(resume_skills))

    # TF-IDF Cosine Similarity
    clean_resume = preprocess_text(resume_text)
    clean_jd = preprocess_text(job_description)

    tfidf_score = 0.0
    if clean_resume and clean_jd:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform([clean_resume, clean_jd])
        sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        tfidf_score = round(float(sim) * 100, 2)

    skill_match_pct = (
        round((len(matched_skills) / len(jd_skills)) * 100, 2) if jd_skills else 0.0
    )

    # Combined weighted match score (60% skill match + 40% TF-IDF similarity)
    overall_match = round((0.6 * skill_match_pct) + (0.4 * tfidf_score), 2) if jd_skills else tfidf_score

    return {
        "extracted_profile": {
            "skills": resume_skills,
            "degrees": extract_degrees(resume_text),
            "experience_years": extract_experience_years(resume_text),
        },
        "job_match_analysis": {
            "overall_match_percentage": overall_match,
            "tfidf_similarity_percentage": tfidf_score,
            "skill_match_percentage": skill_match_pct,
            "required_jd_skills": jd_skills,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
        },
    }