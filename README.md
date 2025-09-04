# 📄 AI Resume Screener (Streamlit App)

This project is an **AI-powered resume screening tool** that matches resumes against a job description using **BERT embeddings (SentenceTransformers)**.  
It extracts text from **PDF/DOCX resumes** and ranks them by similarity to the JD.

## 🚀 Features
- Upload multiple resumes (PDF/DOCX)
- Paste a job description
- AI-based ranking (semantic similarity with BERT)
- Download results as CSV
- Optional missing-skill hints

## 🛠 Tech Stack
- Python, Streamlit
- SentenceTransformers (BERT)
- PyPDF2, docx2txt
- Pandas

## ▶️ Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
