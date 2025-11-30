from src.myproj import hello_world


def test_hello_world() -> None:
    result = hello_world()
    assert len(result.content) > 10

