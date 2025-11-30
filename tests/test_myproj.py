from src.myproj import create_title_for_text


def test_create_title_for_text() -> None:
    result = create_title_for_text("Once upon a time, a dragon lived in a cave.")
    assert result.title == ""
