"""Licence texts and the terms acceptance (licences.py).  Run:  .venv\\Scripts\\python.exe -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import licences  # noqa: E402


def test_restrictions_are_the_whole_attachment_a():
    r = licences.restrictions_from(licences.read(licences.LIC_DIR / "CreativeML-OpenRAIL-M.txt"))
    assert r.startswith("You agree not to use the Model or Derivatives of the Model:")
    assert sum(1 for line in r.splitlines() if line.startswith("- ")) == 11
    assert r.rstrip().endswith("indiscriminate and arbitrarily-targeted use).")


def test_every_document_exists_and_glowjob_comes_first():
    docs = licences.documents()
    assert docs[0][1].name == "NOTICE" and docs[1][1].name == "LICENSE"
    for title, path in docs:
        assert path.is_file(), f"{title}: {path} missing"
    assert "Vizcraft.pl Jacek Jabłonowski" in licences.read(licences.BASE_DIR / "NOTICE")


def test_acceptance_is_stored_per_user(tmp_path, monkeypatch):
    monkeypatch.setattr(licences, "settings_path", lambda: tmp_path / "GlowJob" / "settings.json")
    assert not licences.terms_accepted()
    licences.accept_terms()
    assert licences.terms_accepted()
    monkeypatch.setattr(licences, "TERMS_VERSION", licences.TERMS_VERSION + 1)   # terms changed: ask again
    assert not licences.terms_accepted()
