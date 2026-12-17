"""Copy each frozen post's YAML front matter from its .qmd into _freeze.

With `freeze: true`, Quarto renders a knitr post from the markdown saved in
_freeze/.../execute-results/html.json, which includes a copy of the front
matter as it was when the post last ran. Edits to a post's metadata (title,
description, image-alt, ...) then never reach the site. Run this after changing
a frozen post's front matter:

    python3 scripts/sync_freeze_frontmatter.py

Only the leading `---` block is replaced; the executed body is left alone.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FM = re.compile(r"\A---\n.*?\n---\n", re.S)

changed = 0
for frozen in sorted((ROOT / "_freeze").glob("**/execute-results/html.json")):
    rel = frozen.relative_to(ROOT / "_freeze").parent.parent  # posts/<dir>/<stem>
    qmd = ROOT / rel.parent / f"{rel.name}.qmd"
    if not qmd.exists():
        print(f"skip (no source): {rel}")
        continue
    src_fm = FM.match(qmd.read_text())
    data = json.loads(frozen.read_text())
    md = data["result"]["markdown"]
    if not src_fm or not FM.match(md):
        print(f"skip (no front matter): {rel}")
        continue
    new_md = FM.sub(lambda _: src_fm.group(0), md, count=1)
    if new_md != md:
        data["result"]["markdown"] = new_md
        frozen.write_text(json.dumps(data, indent=2))
        changed += 1
        print(f"synced: {qmd.relative_to(ROOT)}")
print(f"{changed} file(s) updated")
