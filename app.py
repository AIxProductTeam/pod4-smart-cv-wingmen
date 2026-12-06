import streamlit as st
import pdfplumber
from docx import Document
from google import genai

st.set_page_config(page_title="Smart CV Wingman", page_icon="📄")
st.title("Smart CV Wingman")
st.caption("AIxProduct @VGSoM · Pod 4")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

def read_cv(file):
    """Pull the text out of a PDF or Word CV."""
    if file.name.lower().endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    doc = Document(file)
    return "\n".join(p.text for p in doc.paragraphs)

cv_file = st.file_uploader("Upload your CV", type=["pdf", "docx"])
jd_text = st.text_area("Paste the job description (optional for now)")

if cv_file:
    cv_text = read_cv(cv_file)
    with st.expander("See the text we read from your CV"):
        st.text(cv_text)

    if st.button("Get quick feedback"):
        prompt = ("You are a B-school placement reviewer. "
                  "Give 3 short, specific tips to improve this CV.\n\nCV:\n" + cv_text)
        if jd_text:
            prompt += "\n\nTarget job description:\n" + jd_text
        with st.spinner("Reading your CV..."):
            reply = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
        st.write(reply.text)