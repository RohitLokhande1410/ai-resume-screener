import streamlit as st

st.set_page_config(page_title="AI Resume Screener", page_icon="📄", layout="wide")

st.title("📄 AI-Powered Resume Screener")
st.caption("Upload resumes (PDF/DOCX) and paste a job description. The app ranks resumes by semantic similarity.")

import os
import tempfile
from typing import List, Tuple

import PyPDF2
import docx2txt
import pandas as pd
from sentence_transformers import SentenceTransformer, util

# ---- Helpers ----
def extract_text_from_pdf(file) -> str:
    """Robust text extraction from a PDF file-like object."""
    text = []
    try:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text.append(page.extract_text() or "")
    except Exception as e:
        st.warning(f"Failed to read PDF: {e}")
    return "\n".join(text).strip()

def extract_text_from_docx(file) -> str:
    """docx2txt expects a path; save to a temp file then read."""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp.write(file.read())
            tmp_path = tmp.name
        text = docx2txt.process(tmp_path) or ""
        return text.strip()
    except Exception as e:
        st.warning(f"Failed to read DOCX: {e}")
        return ""
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

@st.cache_resource(show_spinner=False)
def load_model():
    # Small, fast & strong for semantic similarity
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

st.subheader("1) Paste Job Description")
job_description = st.text_area("Job Description", height=220, placeholder="Paste the role, responsibilities, and required skills...")

st.subheader("2) Upload Resumes")
uploaded_files = st.file_uploader(
    "Upload one or more resumes (PDF or DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

run_btn = st.button("🔎 Screen Resumes", type="primary")

def read_resume(file) -> Tuple[str, str]:
    """
    Returns (filename, extracted_text). Resets file cursor for safety.
    """
    name = file.name
    suffix = os.path.splitext(name)[1].lower()

    # Reset pointer each time, since some libs read the stream
    file.seek(0)
    if suffix == ".pdf":
        text = extract_text_from_pdf(file)
    elif suffix == ".docx":
        file.seek(0)
        text = extract_text_from_docx(file)
    else:
        text = ""

    return name, text

def clean_text(t: str) -> str:
    return " ".join(t.split())

def score_resumes(jd: str, resumes: List[Tuple[str, str]]) -> pd.DataFrame:
    """
    resumes: list of (filename, text)
    returns a DataFrame with name, score, preview
    """
    # Filter out empties
    valid = [(n, t) for (n, t) in resumes if t and t.strip()]
    if not valid:
        return pd.DataFrame(columns=["Resume", "Similarity", "Preview"])

    names = [n for n, _ in valid]
    texts = [clean_text(t) for _, t in valid]

    jd_emb = model.encode(clean_text(jd), convert_to_tensor=True)
    res_embs = model.encode(texts, convert_to_tensor=True)

    sims = util.cos_sim(jd_emb, res_embs)[0].cpu().tolist()

    # Build table
    rows = []
    for name, text, s in zip(names, texts, sims):
        preview = (text[:500] + "…") if len(text) > 500 else text
        rows.append({"Resume": name, "Similarity": round(float(s), 4), "Preview": preview})

    df = pd.DataFrame(rows).sort_values("Similarity", ascending=False).reset_index(drop=True)
    return df

if run_btn:
    if not job_description.strip():
        st.warning("Please paste a job description.")
    elif not uploaded_files:
        st.warning("Please upload at least one resume.")
    else:
        with st.spinner("Reading resumes and computing semantic similarity..."):
            parsed = [read_resume(f) for f in uploaded_files]
            results = score_resumes(job_description, parsed)

        if results.empty:
            st.error("No readable resumes found. Make sure files are valid PDFs or DOCX.")
        else:
            st.subheader("📊 Ranked Resumes")
            st.dataframe(results, use_container_width=True, height=400)

            # Download CSV
            csv = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download results as CSV",
                data=csv,
                file_name="resume_screening_results.csv",
                mime="text/csv"
            )

            # Top match highlight
            top = results.iloc[0]
            st.success(f"🏆 Top match: **{top['Resume']}** (Similarity: {top['Similarity']})")
