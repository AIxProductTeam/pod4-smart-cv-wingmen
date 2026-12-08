"""The one place that talks to Gemini. Every AI call in the project goes through generate()."""
import streamlit as st
from google import genai

from config import MODEL

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def generate(contents, config=None):
    """Send one request to Gemini with the project's model and return the reply."""
    return client.models.generate_content(model=MODEL, contents=contents, config=config)
