import json
import streamlit as st
from extractor import extract_resume_text, analyze_resume

st.set_page_config(
    page_title="AI Resume Skill Extractor",
    page_icon="📄",
    layout="wide",
)

st.title("📄 AI Resume Skill Extractor & Job Matcher")
st.caption("Upload a PDF or DOCX resume and compare it against a target Job Description using NLP & TF-IDF Cosine Similarity.")

SAMPLE_JDS = {
    "Custom (Paste your own)": "",
    "AI / Machine Learning Engineer": (
        "We are looking for an AI / Machine Learning Engineer with 2+ years of experience. "
        "Required skills: Python, Machine Learning, Deep Learning, NLP, Scikit-learn, "
        "TensorFlow or PyTorch, Pandas, NumPy, SQL, Git, Docker, and Streamlit or FastAPI. "
        "BS or MS in Computer Science or Data Science preferred."
    ),
    "Data Analyst": (
        "Seeking a Data Analyst with 1+ years of experience in Python, SQL, Excel, "
        "Power BI or Tableau, Pandas, Data Analysis, Data Visualization, and Statistics. "
        "Bachelor's degree in Computer Science, Statistics, or related field."
    ),
    "Full Stack Software Developer": (
        "Looking for a Software Developer skilled in Python, JavaScript, TypeScript, React, "
        "Node.js, FastAPI or Django, PostgreSQL, MongoDB, REST API, Git, and Docker. "
        "BS in Software Engineering or Computer Science."
    ),
}

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Upload Resume")
    uploaded_file = st.file_uploader("Choose a PDF or DOCX file", type=["pdf", "docx"])

with col2:
    st.subheader("2. Target Job Description")
    selected_role = st.selectbox("Quick Sample JD (optional):", list(SAMPLE_JDS.keys()))
    job_description = st.text_area(
        "Paste Job Description here:",
        value=SAMPLE_JDS[selected_role],
        height=160,
        placeholder="Paste the job requirements, skills, and qualifications...",
    )

if st.button("Analyze Resume", type="primary", use_container_width=True):
    if not uploaded_file:
        st.warning("Please upload a PDF or DOCX resume first.")
    elif not job_description.strip():
        st.warning("Please enter or select a Job Description.")
    else:
        with st.spinner("Extracting skills and calculating match score..."):
            try:
                resume_text = extract_resume_text(uploaded_file.name, uploaded_file.read())
                if not resume_text.strip():
                    st.error("Could not extract readable text from this file. Please try another PDF or DOCX.")
                else:
                    result = analyze_resume(resume_text, job_description)
                    profile = result["extracted_profile"]
                    match = result["job_match_analysis"]

                    st.divider()
                    st.subheader("📊 Match Overview")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Overall Match", f"{match['overall_match_percentage']}%")
                    m2.metric("Skill Match", f"{match['skill_match_percentage']}%")
                    m3.metric("TF-IDF Similarity", f"{match['tfidf_similarity_percentage']}%")
                    exp_label = f"{profile['experience_years']} yrs" if profile["experience_years"] else "Not stated"
                    m4.metric("Experience", exp_label)

                    st.progress(min(int(match["overall_match_percentage"]), 100))

                    c1, c2 = st.columns(2)
                    with c1:
                        st.subheader("✅ Matched Skills")
                        if match["matched_skills"]:
                            st.success(", ".join(match["matched_skills"]))
                        else:
                            st.info("No matching skills found from the database.")

                        st.subheader("🎓 Education / Degrees")
                        if profile["degrees"]:
                            for deg in profile["degrees"]:
                                st.write(f"- {deg}")
                        else:
                            st.write("No degree pattern detected.")

                    with c2:
                        st.subheader("❌ Missing Skills (Skill Gap)")
                        if match["missing_skills"]:
                            st.error(", ".join(match["missing_skills"]))
                        else:
                            st.success("No missing skills! Great fit.")

                        st.subheader("🛠️ All Extracted Resume Skills")
                        if profile["skills"]:
                            st.write(", ".join(profile["skills"]))
                        else:
                            st.write("No known technical skills detected.")

                    with st.expander("🧾 View Extracted JSON Profile", expanded=True):
                        st.json(result)
                        st.download_button(
                            label="Download JSON Profile",
                            data=json.dumps(result, indent=2),
                            file_name="resume_profile.json",
                            mime="application/json",
                        )

            except Exception as e:
                st.error(f"Error processing resume: {e}")