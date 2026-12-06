# AI Resume Skill Extractor & Job Matcher

An NLP and Machine Learning web application built with **Python, Scikit-learn, PyPDF2, python-docx, and Streamlit** that parses PDF/DOCX resumes, extracts technical skills, degrees, and experience years, and computes a match score & skill-gap analysis against a target Job Description.

## Features
- **PDF & DOCX Resume Parsing:** Extracts text from uploaded `.pdf` and `.docx` resumes.
- **NLP Entity Extraction:** Identifies technical skills/tools, academic degrees, and years of experience.
- **Similarity & Skill-Gap Scoring:** Computes TF-IDF Cosine Similarity and skill-match percentage, highlighting matched and missing skills.
- **Interactive Web UI:** Displays match metrics, skill gaps, and a downloadable JSON profile.

## Project Structure
- `app.py` — Streamlit web interface
- `extractor.py` — Text extraction, NLP preprocessing, entity extraction, and TF-IDF similarity pipeline
- `requirements.txt` — Python dependencies
- `sample_resumes/` — Sample DOCX resumes for testing

## Installation & Running Locally
```bash
pip install -r requirements.txt
streamlit run app.py