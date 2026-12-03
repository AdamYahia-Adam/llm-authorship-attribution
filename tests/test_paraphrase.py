import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from make_paraphrases import quality, tidy  # noqa: E402  (mlx is imported lazily)


def test_tidy_removes_chatty_preamble_and_quotes():
    assert tidy('Here is the paraphrased text:\n\n"A new sentence."') == "A new sentence."
    assert tidy("Sure! Here's a rewritten version:\nText body.") == "Text body."


def test_tidy_leaves_normal_text():
    assert tidy("Here we go again, said the author.") == "Here we go again, said the author."


def test_quality_scores():
    q = quality("a b c d", "a b c d")
    assert q == {"len_ratio": 1.0, "word_overlap": 1.0}
    assert quality("a b c d", "w x y z")["word_overlap"] == 0.0
