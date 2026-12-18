"""Turns an agent run into what the student actually needs: the changes to make, section by section.

No personal details go in: only the bullets that changed, the bullets still worth improving and the scores.
"""
from io import BytesIO

from docx import Document
from docx.shared import Pt, RGBColor

from services.cv_reader import parse_cv


def _key(text):
    return " ".join(str(text).split()).lower()


def section_of_bullet(cv_text, bullet):
    """Which CV section a bullet came from, e.g. "Work Experience" (or "Other")."""
    key = _key(bullet)
    for section, item in parse_cv(cv_text):
        item_key = _key(item)
        if item_key.startswith(key) or key.startswith(item_key):
            return section.split("(")[0].strip().title() or "Other"
    return "Other"


def group_by_section(cv_text, changes):
    """{section: [change, ...]}, in the order the sections appear in the CV."""
    grouped = {}
    for change in changes:
        grouped.setdefault(section_of_bullet(cv_text, change["before"]), []).append(change)
    return grouped


def changes_docx(grouped, still_to_fix, score_start, score_now, role):
    """A short Word file: replace this bullet with that one, section by section."""
    doc = Document()
    doc.styles["Normal"].font.size = Pt(11)
    doc.add_heading("Smart CV Wingman: changes for your CV", level=1)
    doc.add_paragraph(f"Target role: {role}    Score: {score_start} → {score_now} out of 100")
    doc.add_paragraph("Copy each new bullet into your VGSoM template in place of the old one. "
                      "Every number comes from your CV or from your own answers.")
    for section, changes in grouped.items():
        doc.add_heading(section, level=2)
        for change in changes:
            old = doc.add_paragraph(style="List Bullet")
            run = old.add_run("Replace: ")
            run.bold = True
            old_run = old.add_run(change["before"])
            old_run.font.strike = True
            old_run.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
            new = doc.add_paragraph()
            new.paragraph_format.left_indent = Pt(18)
            new.add_run("With: ").bold = True
            new.add_run(change["after"])
    if still_to_fix:
        doc.add_heading("Still worth improving", level=2)
        doc.add_paragraph("Add real numbers (team size, %, money, time saved) to these if you have them:")
        for bullet in still_to_fix:
            doc.add_paragraph(bullet, style="List Bullet")
    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
