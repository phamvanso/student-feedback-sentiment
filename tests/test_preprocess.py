import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from preprocess import clean, segment


def test_clean_unifies_unicode_forms():
    word = "Tiếng Việt"
    assert clean(unicodedata.normalize("NFD", word)) == clean(word) == "tiếng việt"


def test_clean_collapses_spaces():
    assert clean("  thầy \n  dạy hay ") == "thầy dạy hay"


def test_segment_joins_compound_words():
    assert "sinh_viên" in segment("Sinh viên rất thích môn học")
