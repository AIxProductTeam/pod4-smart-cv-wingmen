"""The one place that talks to Gemini. Every AI call in the project goes through generate()."""
import time

import streamlit as st
from google import genai
from google.genai import errors

from config import GEMINI_RETRY_WAITS, MODEL

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def _can_retry(err):
    """Busy (429) and server (5xx) errors can clear up; bad requests, wrong model or bad key never will."""
    code = getattr(err, "code", None) or 0
    return code == 429 or code >= 500


def generate(contents, config=None):
    """Send one request to Gemini; retry busy/server errors with increasing waits, then raise."""
    waits = (0,) + tuple(GEMINI_RETRY_WAITS)
    for attempt, wait in enumerate(waits):
        if wait:
            time.sleep(wait)
        try:
            return client.models.generate_content(model=MODEL, contents=contents, config=config)
        except errors.APIError as err:
            if not _can_retry(err) or attempt == len(waits) - 1:
                raise