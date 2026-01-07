import streamlit as st
import requests

API_URL = st.secrets.get("API_URL", "http://127.0.0.1:8000")  # local default

st.title("AI Resume Screener")

resume_text = st.text_area("Paste your resume", height=250)
job_description = st.text_area("Paste the job description", height=250)
threshold = st.slider("Match threshold", 0, 100, 20)

if st.button("Run match"):
    if not resume_text.strip() or not job_description.strip():
        st.error("Please paste both your resume and the job description.")
    else:
        with st.spinner("Running..."):
            resp = requests.post(
                f"{API_URL}/match",
                json={
                    "resume_text": resume_text,
                    "job_description": job_description,
                    "threshold": threshold,
                },
                timeout=300,
            )
        if resp.ok:
            data = resp.json()
            st.success(f"Compatibility Score: {data.get('compatibility_score')}%")
            st.write("Assessment:", data.get("compatibility_assessment"))

            st.subheader("Strengths")
            st.write(data.get("strengths", []))

            st.subheader("Gaps")
            st.write(data.get("gaps", []))

            st.subheader("Recommendations")
            st.write(data.get("recommendations", []))

            st.subheader("Advisory Feedback")
            st.json(data.get("advisory_feedback", {}))

            if data.get("cover_letter_generated"):
                st.subheader("Cover Letter")
                st.text_area("Generated cover letter", data.get("cover_letter", ""), height=300)
        else:
            st.error(f"API error {resp.status_code}: {resp.text}")
