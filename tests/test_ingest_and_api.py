import zipfile

import pytest

from dalil import Engine
from dalil.loaders import LoadError, detect_lang, find_files, load_file
from dalil.cli import main


class FakeChat:
    name = "fake"

    def chat(self, system, user):
        return "The notice period is 30 days [S1]."


def make_docx(path, paragraphs):
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = ('<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
           f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", xml)


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "policy.md").write_text("# Policy\n\nThe notice period is 30 days for all staff.", encoding="utf-8")
    (d / "عقد.txt").write_text("مدة الإشعار ثلاثون يوما لجميع الموظفين في الشركة.", encoding="utf-8")
    make_docx(d / "hr.docx", ["Annual leave is 21 days.", "Sick leave is 10 days."])
    (d / "notes.xyz").write_text("ignored")
    (d / ".hidden.txt").write_text("ignored")
    return d


def test_loaders(folder):
    names = [p.name for p in find_files(folder)]
    assert names == ["hr.docx", "policy.md", "عقد.txt"]
    assert "Annual leave is 21 days." in load_file(folder / "hr.docx")
    assert detect_lang(load_file(folder / "عقد.txt")) == "ar"


def test_pdf_roundtrip(tmp_path):
    pytest.importorskip("pypdf")
    reportlab = pytest.importorskip("reportlab.pdfgen.canvas")
    pdf = tmp_path / "a.pdf"
    c = reportlab.Canvas(str(pdf))
    c.drawString(72, 700, "The probation period lasts three months.")
    c.save()
    assert "probation period" in load_file(pdf)


def test_empty_file_is_an_error(tmp_path):
    f = tmp_path / "e.txt"
    f.write_text("   ")
    with pytest.raises(LoadError):
        load_file(f)


def test_engine_add_folder_search_ask(folder, tmp_path):
    with Engine(tmp_path / "t.db", embedder="hashing", chat=FakeChat()) as eng:
        results = eng.add_folder(folder)
        assert len(results) == 3 and all(r.stats for r in results)
        hits = eng.search("annual leave days", top_k=3)
        assert hits[0].chunk.doc_id == "hr.docx"
        res = eng.ask("What is the notice period?")
        assert res.status.value == "answered"
        # idempotent re-ingest
        assert all(r.stats.skipped for r in eng.add_folder(folder))


def test_cli_ingest_folder_then_search(folder, tmp_path, capsys):
    db = str(tmp_path / "c.db")
    assert main(["--db", db, "--embedder", "hashing", "ingest", str(folder)]) == 0
    assert "3 docs" in capsys.readouterr().out
    assert main(["--db", db, "--embedder", "hashing", "search", "sick leave", "--json"]) == 0
    assert "hr.docx" in capsys.readouterr().out


def test_cli_ingest_empty_folder_errors(tmp_path, capsys):
    d = tmp_path / "empty"
    d.mkdir()
    assert main(["--db", str(tmp_path / "x.db"), "--embedder", "hashing", "ingest", str(d)]) == 1
