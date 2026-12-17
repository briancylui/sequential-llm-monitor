"""Assemble slides/slides/*.html (in deck.json order) into one HTML page for printing to PDF.
Usage: build_deck_pdf.py slides out.html   then print with headless Chrome (see README)."""
import json
import re
import sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
deck = json.loads((root / "deck.json").read_text())
blobs = {k: (Path.cwd() / v).as_uri() for k, v in json.loads(Path("results/deck/blobs.json").read_text()).items()}
secs = []
for sid in deck["order"]:
    s = (root / "slides" / f"{sid}.html").read_text()
    s = re.sub(r"<aside>.*?</aside>", "", s, flags=re.S)
    s = re.sub(r"/_blob/([0-9a-f]{32})", lambda m: blobs[m.group(1)], s)
    secs.append(s)
links = "".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in deck["faces"].values())
out.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>{deck['title']}</title>{links}
<style>@page{{size:1920px 1080px;margin:0}}*{{margin:0;box-sizing:border-box}}
html,body{{background:#fff}}section{{width:1920px;height:1080px;position:relative;overflow:hidden;break-after:page}}
table{{border-spacing:0}}img{{display:block}}</style></head><body>{''.join(secs)}</body></html>""")
