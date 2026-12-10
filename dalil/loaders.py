"""Read user files (TXT, MD, DOCX, PDF) into plain text.

TXT, MD and DOCX need nothing beyond the standard library. PDF uses the optional
`pypdf` package (`pip install dalil[pdf]`) and falls back to the `pdftotext`
command when it is installed.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from xml.etree import ElementTree

SUPPORTED = {".txt", ".md", ".markdown", ".docx", ".pdf"}
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
_LATIN = re.compile(r"[A-Za-z]")


class LoadError(RuntimeError):
    pass


def detect_lang(text: str) -> str:
    sample = text[:5000]
    ar, la = len(_ARABIC.findall(sample)), len(_LATIN.findall(sample))
    return "ar" if ar > la else "en"


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1256", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def _read_docx(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as z:
            root = ElementTree.fromstring(z.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise LoadError(f"{path.name}: not a valid .docx file") from exc
    paragraphs = []
    for p in root.iter(f"{_W}p"):
        parts = []
        for node in p.iter():
            if node.tag == f"{_W}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{_W}tab":
                parts.append("\t")
        line = "".join(parts).strip()
        if line:
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        PdfReader = None
    if PdfReader is not None:
        try:
            pages = [(pg.extract_text() or "").strip() for pg in PdfReader(str(path)).pages]
        except Exception as exc:  # pypdf raises many types on damaged files
            raise LoadError(f"{path.name}: cannot read PDF ({exc})") from exc
        return "\n\n".join(p for p in pages if p)
    exe = shutil.which("pdftotext")
    if exe:
        out = subprocess.run([exe, "-layout", str(path), "-"], capture_output=True)
        if out.returncode == 0:
            return out.stdout.decode("utf-8", "replace")
    raise LoadError(f"{path.name}: PDF support needs `pip install dalil[pdf]` "
                    "(or the pdftotext command)")


def load_file(path: str | Path) -> str:
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".txt", ".md", ".markdown"):
        text = _read_text(p)
    elif ext == ".docx":
        text = _read_docx(p)
    elif ext == ".pdf":
        text = _read_pdf(p)
    else:
        raise LoadError(f"{p.name}: unsupported type '{ext}'")
    text = text.replace("\r\n", "\n").strip()
    if not text:
        raise LoadError(f"{p.name}: no extractable text (scanned PDF? OCR is not supported)")
    return text


def find_files(folder: str | Path) -> list[Path]:
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"not a folder: {root}")
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in SUPPORTED
                  and not any(part.startswith(".") for part in p.relative_to(root).parts))
