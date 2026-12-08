"""Reading a CV file and splitting it into sections and bullets."""
import pdfplumber
from docx import Document

from config import ALL_SECTIONS, BULLET_MARKS


def read_cv(file):
    """Pull the text out of a PDF or Word CV."""
    if file.name.lower().endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    doc = Document(file)
    return "\n".join(p.text for p in doc.paragraphs)


def section_of(line):
    """If the line is a section heading (e.g. 'WORK EXPERIENCE'), return it in lowercase; otherwise None."""
    clean = line.strip(" :|").lower()
    if len(clean) > 40:
        return None
    if clean == "por":
        return clean
    return clean if any(name in clean for name in ALL_SECTIONS) else None


def parse_cv(cv_text):
    """Split the CV into (section, bullet) pairs, joining lines that wrapped back into one bullet."""
    items, section, current = [], "other", None
    for raw in cv_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = section_of(line)
        if heading:
            if current:
                items.append((section, current))
                current = None
            section = heading
            continue
        has_marker = line[0] in BULLET_MARKS
        text = line.lstrip(BULLET_MARKS + " ").strip()
        continues = (not has_marker and current is not None and
                     (text[:1].islower() or current.rstrip().endswith((",", "–", "-", "&", "and"))))
        if continues:
            current += " " + text
        else:
            if current:
                items.append((section, current))
            current = text
    if current:
        items.append((section, current))
    return [(s, b) for s, b in items if len(b) >= 25]
