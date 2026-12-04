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


def test_filters_flag_each_failure():
    import pandas as pd
    from check_paraphrases import apply_filters
    df = pd.DataFrame({
        "text": ["fine new words here", "copy", "off topic", "x x x x x x x x x x", "short"],
        "similarity": [0.9, 0.99, 0.3, 0.9, 0.9],
        "word_overlap": [0.5, 0.95, 0.4, 0.5, 0.5],
        "len_ratio": [1.0, 1.0, 1.0, 1.0, 0.2],
    })
    out = apply_filters(df, min_sim=0.75, max_overlap=0.8)
    assert out["keep"].tolist() == [True, False, False, False, False]
    assert out.loc[1, "fail_copy"] and out.loc[2, "fail_meaning"]
    assert out.loc[3, "fail_repetition"] and out.loc[4, "fail_length"]


def test_paired_comparison():
    import pandas as pd
    from paired_paraphrase import paired
    orig = pd.DataFrame({"doc_id": ["a", "b"], "true": ["x", "y"], "pred": ["x", "y"],
                         "max_prob": [0.9, 0.8]})
    para = pd.DataFrame({"doc_id": ["a", "b"], "true": ["x", "y"], "pred": ["x", "x"],
                         "max_prob": [0.7, 0.6]})
    out = paired(orig, para)
    assert out["n_pairs"] == 2
    assert out["accuracy_original"] == 1.0 and out["accuracy_paraphrase"] == 0.5
