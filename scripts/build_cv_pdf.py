"""Build files/DeBusk-Lane_CV.pdf from CV.qmd.

Usage (from the repo root):  python3 scripts/build_cv_pdf.py
Needs: quarto (for its bundled pandoc) and weasyprint.

CV.qmd stays the single source: this script drops the web-only parts
(YAML header, the date line and PDF link, the social-icon footer), converts the
rest with pandoc and prints it with scripts/cv_print.css.
"""
import re
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "CV.qmd"
CSS = ROOT / "scripts" / "cv_print.css"
OUT = ROOT / "files" / "DeBusk-Lane_CV.pdf"

text = SRC.read_text()
text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)     # YAML header
text = text.split("::: {.column-page-inset")[0]                # social-icon footer
text = re.sub(r"^\*Updated:.*$\n?", "", text, flags=re.M)      # web date line
text = re.sub(r"^\[.*Download PDF.*$\n?", "", text, flags=re.M)
text = re.sub(r'<hr size="\d+">', "", text)                    # web dividers
text = text.replace(r"mldebusklane\@gmail.com", "mldebusklane@gmail.com")

body = subprocess.run(
    ["quarto", "pandoc", "-f", "markdown", "-t", "html5"],
    input=text, capture_output=True, text=True, check=True,
).stdout

# Turn bare DOI URLs into links.
body = re.sub(r"(?<![\"'>])(https://doi\.org/\S+?)(?=[\s<]|\.?</p>)", r'<a href="\1">\1</a>', body)

stamp = date.today().strftime("%B %Y")
html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Curriculum Vitae: Morgan 'Les' DeBusk-Lane, Ph.D.</title>
<meta name="author" content="Morgan 'Les' DeBusk-Lane">
</head><body data-updated="{stamp}">{body}</body></html>"""

OUT.parent.mkdir(exist_ok=True)
subprocess.run(
    ["weasyprint", "-s", str(CSS), "-", str(OUT)],
    input=html, text=True, check=True,
)
print(f"Wrote {OUT.relative_to(ROOT)}")
