import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_m4 import strip_prompt  # noqa: E402


def test_strips_exact_prompt_copy():
    prompt = "Write a detailed response for the question.\nQuestion:\nWhy?\nAnswer:\n"
    text, was = strip_prompt(prompt + "Because of X.", prompt)
    assert was and text == "Because of X."


def test_strips_templated_prompt_by_marker():
    template = 'Generate an abstract for a Wikipedia article with a title: "{title}". Abstract:\n'
    machine = 'Generate an abstract for a Wikipedia article with a title: "Foo". Abstract:\nFoo is a town.'
    text, was = strip_prompt(machine, template)
    assert was and text == "Foo is a town."


def test_strips_leading_instruction_lines():
    machine = " Please write a peer review for the paper.\nThe paper proposes a method."
    text, was = strip_prompt(machine, "Please write a peer review for the paper of + title")
    assert was and text == "The paper proposes a method."


def test_leaves_normal_text_alone():
    text, was = strip_prompt("The paper proposes a method.", "Write a review")
    assert not was and text == "The paper proposes a method."


def test_strips_wikihow_template_with_multiline_fields():
    template = ("Write a WikiHow article.\nTitle:\n{title}\nHeadline:\n{headline}\n"
                "Article content:\n")
    machine = ("Write a WikiHow article.\nTitle:\nHow to X\nHeadline:\nStep one., Step two.\n"
               "Article content:\nFirst, do this.")
    text, was = strip_prompt(machine, template)
    assert was and text == "First, do this."
