import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_attrib.encoder import transform_text  # noqa: E402  (torch is imported lazily)


def test_newline_marker_keeps_paragraph_breaks_visible():
    assert transform_text("a\nb", "newline_marker") == "a ¶ b"


def test_strip_newlines_removes_them():
    assert transform_text("a\n\nb  c", "strip_newlines") == "a b c"


def test_no_transform():
    assert transform_text("a\nb", None) == "a\nb"
