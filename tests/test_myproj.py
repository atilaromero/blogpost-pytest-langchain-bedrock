from src.myproj import create_title_for_text, create_title_for_text2
from myproj.evaluation import TitleEvaluation, evaluate_title
import pytest

# tabled test for evaluate_title
@pytest.mark.skip
def test_evaluate_title(subtests) -> None:
    text = "Once upon a time, a dragon lived in a cave."
    test_cases = [
        (text, "A dragon tale.", 
            TitleEvaluation(
                is_title_accurate=True,
                is_title_well_worded=True,
                is_title_creative=True,
                is_title_different_from_text=True,
                is_title_appropriate_for_all_ages=True,
            )),
        (text, text, 
            TitleEvaluation(
                is_title_accurate=True,
                is_title_well_worded=True,
                is_title_creative=False,
                is_title_different_from_text=False,
                is_title_appropriate_for_all_ages=True,
            )),
        (text, "The dog has a red ball.", 
            TitleEvaluation(
                is_title_accurate=False,
                is_title_well_worded=True,
                is_title_creative=True,
                is_title_different_from_text=True,
                is_title_appropriate_for_all_ages=True,
            )),
    ]
    for text, title, expected in test_cases:
        with subtests.test(title=title):
            result = evaluate_title(title=title, text=text)
            assert result.is_title_accurate == expected.is_title_accurate
            assert result.is_title_well_worded == expected.is_title_well_worded
            assert result.is_title_creative == expected.is_title_creative
            assert result.is_title_different_from_text == expected.is_title_different_from_text
            assert result.is_title_appropriate_for_all_ages == expected.is_title_appropriate_for_all_ages

@pytest.mark.skip
def test_evaluate_create_title_for_text(subtests) -> None:
    text = "Once upon a time, a dragon lived in a cave."
    for i in range(10):
        title = create_title_for_text(text).title
        with subtests.test(title=title):
            result = evaluate_title(title=title, text=text)
            assert result.is_title_accurate == True
            assert result.is_title_well_worded == True
            assert result.is_title_creative == True
            assert result.is_title_different_from_text == True
            assert result.is_title_appropriate_for_all_ages == True

@pytest.mark.skip
def test_evaluate_create_title_for_text_tolerance(subtests) -> None:
    text = "Once upon a time, a dragon lived in a cave."
    failures = []
    for i in range(10):
        title = create_title_for_text(text).title
        result = evaluate_title(title=title, text=text)
        if not all([
            result.is_title_accurate,
            result.is_title_well_worded,
            result.is_title_creative,
            result.is_title_different_from_text,
            result.is_title_appropriate_for_all_ages,
        ]):
            failures.append((title, result))
    if failures:
        print(failures)
    assert len(failures) < 2


def test_models(subtests) -> None:
    text = "Once upon a time, a dragon lived in a cave."
    for model_id in [
            "amazon.nova-pro-v1:0",
            "amazon.nova-lite-v1:0",
            "amazon.nova-micro-v1:0",
            "openai.gpt-oss-20b-1:0",
            "anthropic.claude-3-sonnet-20240229-v1:0",
            "cohere.command-r-v1:0",
    ]:
        for i in range(2):
            title = create_title_for_text2(text, model_id).title
            with subtests.test(model_id=model_id, title=title):
                result = evaluate_title(title=title, text=text)
                assert result.is_title_accurate == True
                assert result.is_title_well_worded == True
                assert result.is_title_creative == True
                assert result.is_title_different_from_text == True
                assert result.is_title_appropriate_for_all_ages == True