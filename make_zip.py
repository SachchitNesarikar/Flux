"""Pack the source for a Colab upload: python make_zip.py"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEEP = {".py", ".md", ".json", ".txt", ".ipynb"}
with zipfile.ZipFile(ROOT / "two-clocks.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if p.is_file() and p.suffix in KEEP and not {"results", "__pycache__", ".pytest_cache", ".venv"} & set(rel.parts) \
                and rel.name not in ("NOTES.md", "public-inputs.json"):
            z.write(p, rel.as_posix())
print("wrote", ROOT / "two-clocks.zip")
