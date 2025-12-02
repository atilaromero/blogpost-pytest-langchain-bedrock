# Using pytest to test LLMs, with LangChain and BedRock

### The problem

LLMs can be used to complement traditional software, specially for subjective tasks.
For example, it can be used to generate titles for e-mails or texts, and this can be a small part of a larger system, in which LLMs may not be the main component.

But while for traditional software tests can be used validate its behavior, how can we do the same with LLMs, since they are less deterministic?

Using a temperature of zero (this is one parameter many LLMs have), will make it produce always the same result for the same input.
This can be useful on some cases, but not always. For example, after changing the prompt text, how can we validate if the quality of the result has improved or got worse?

In this blog post, we will explore one strategy to test LLMs. The idea is to define some objective criteria to evaluate the results, and use another LLM to evaluate if the results meet those criteria.

### Technology stack

There are many options out there to work with LLMs, and this is a field that is changing fast.

Here we will use Python, uv (a python project manager), pytest (a testing framework), LangChain and BedRock. LangChain is a framework to work with LLMs, and it has a good set of tools to create both simple and complex workflows. BedRock is a service provided by AWS to call LLMs, making it easy to use LLMs from different providers and keep all costs in one place. Both solutions offer more options and services than what we will use here, but this is a good starting point.

### Project setup
First, create the project directory:

```bash
# Create project directory and start a git repository
uv init --app --package myproj
cd myproj
git add .
git commit -m "uv init"
```

The command `uv init` will boostrap a basic project structure. The option `--app` adds a `[project.scripts]` section to the `pyproject.toml` file, so we can run the application using `uv run myproj`, while the option `--package` creates a `src/myproj` directory, instead of placing files in the root directory. The `uv init` command also initializes git.

### LangChain and BedRock setup

UV creates a initial main function in `src/myproj/__init__.py`, which should look like this:

```python
def main() -> None:
    print("Hello from myproj!")
```

The next goal is to modify the main function to call an LLM using BedRock. This will require boto3, which is the AWS SDK for Python, langchain-aws, and botocore[crt], which is required to use the login credential provider.

```bash
uv add langchain-aws boto3 botocore[crt]
```

Then change the content of `src/myproj/__init__.py` to:

```python
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import SystemMessage, HumanMessage


def hello_world():
    llm = ChatBedrockConverse(model_id="amazon.nova-pro-v1:0")
    return llm.invoke([
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Hello, how are you?"),
    ])
```

Here Bedrock is providing the LLM model, while LangChain is calling that model.

AWS credentials are required to call the BedRock API. There are multiple ways to configure AWS credentials, but for the purpose of this example, one solution is to use:

```bash
aws login
```

### Testing

This is the perfect moment to add a test.

*Before* this point, we didn't have any code to test, so if we tried to write a test, it would be unclear which parameter to use and which return type to expect.

At this moment, the test will answer a real doubt: "Is the program working?"

*After* this point, if we skip the test and call the command line and are happy with the result, then we know it already works, and the test will not add value right away.
This instinct to run the command line and see if the program works indicates the natural moment to create the test.
The intent is to check if the program works, and on the command line it is just manual testing. By adding a unit test instead, the check becomes part of the code base, and can be repeated on every subsequent change.

Add pytest to the project:

```bash
uv add --dev pytest
```

And create the test file `tests/test_myproj.py`:

```python
from src.myproj import hello_world


def test_hello_world() -> None:
    result = hello_world()
    assert result.content == ""
```


Then run the test with:

```bash
uv run python -m pytest
```

This first time, that assert is certain to fail. The goal is to look the output of the test to get an idead of what the hello_world function is returning. Later, we will modify the test to assert something more meaningful.

The error message should look something like this:

```bash
>       assert result.content == ""
E       assert "Hello! I don...st you today?" == ''
E         
E         + Hello! I don't have personal experiences or emotions, so I don't feel moods or states like humans do. However, I'm fully operational and ready to help you with any information or assistance you need. How can I assist you today?

tests/test_myproj.py:6: AssertionError
==================================== short test summary info =====================================
FAILED tests/test_myproj.py::test_hello_world - assert "Hello! I don...st you today?" == ''
======================================= 1 failed in 1.67s ========================================
```

This shows the response from the LLM. Now to make the test pass, change it to:

```python
from src.myproj import hello_world


def test_hello_world() -> None:
    result = hello_world()
    assert len(result.content) > 10
```

### Structured output

So far we checked we could use the LLM. The next step is to use it to get a structured output, which is useful to integrate the LLM into a larger system.

For this example, the LLM will have the task of creating a title for a given text. The output will be a JSON object with a single field, `title`, which will be the title for the text.

Pydantic is a library to define data models, and it will be used to define the structure of the output from the LLM.

```bash
uv add pydantic
```

Then change `src/myproj/__init__.py` to:

```python
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel


class TitleForText(BaseModel):
    title: str


def create_title_for_text(text: str) -> TitleForText:
    llm = ChatBedrockConverse(model_id="amazon.nova-pro-v1:0").with_structured_output(
        schema=TitleForText
    )
    return llm.invoke([
        SystemMessage(content="You will be given a text. Your only task is to create a title for it."),
        HumanMessage(content=text),
    ])
```

And change the test file `tests/test_myproj.py` to this:

```python
from src.myproj import create_title_for_text


def test_create_title_for_text() -> None:
    result = create_title_for_text("Once upon a time, a dragon lived in a cave.")
    assert result.title == ""
```

Upon running the test, the failure will look something like this:

```bash
>       assert result.title == ""
E       AssertionError: assert 'Once Upon a ...gon in a Cave' == ''
E         
E         + Once Upon a Time: The Tale of a Dragon in a Cave

tests/test_myproj.py:6: AssertionError
====================== short test summary info =======================
FAILED tests/test_myproj.py::test_create_title_for_text - AssertionError: assert 'Once Upon a ...gon in a Cave' == ''
========================= 1 failed in 1.17s ==========================
```

Even for a structure so simple as a single string field, having structured output is useful, because it prevents the LLM from adding extra text, like "Sure, here is the title: ".

### Testing LLM results

Now that we have a structured output, we can finally try to evaluate if the LLM results are good.

For that we will use a second LLM which will perform this task.

Add TitleEvaluation and evaluate_title to `src/myproj/evaluation.py`:

```python
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel

class TitleEvaluation(BaseModel):
    is_title_accurate: bool
    is_title_well_worded: bool
    is_title_creative: bool
    is_title_different_from_text: bool
    is_title_appropriate_for_all_ages: bool


def evaluate_title(*, title: str, text: str) -> TitleEvaluation:
    llm = ChatBedrockConverse(model_id="amazon.nova-pro-v1:0").with_structured_output(
        schema=TitleEvaluation
    )
    return llm.invoke([
        SystemMessage(content="""You will be given a title and a text. Evaluate the title generated for the text."""),
        HumanMessage(content="The following message is the text."),
        HumanMessage(content=text),
        HumanMessage(content="The following message is a title generated for the text."),
        HumanMessage(content=title),
    ])
```

Here, TitleEvaluation is the structured output of the evaluation task. The second LLM will take the title created by the first LLM and judge it according to the criteria in TitleEvaluation.

The evaluate_title function defines the prompt for that evaluation task, informing the LLM about the original text and the generated title.

But before feeding the evaluation LLM with real data, let's check if it is working by running it with a few test cases. What happens if it is given a title that does not describe the text? Or if the title is just the text itself? It should be able to detect that.

Add a test for evaluate_title in `tests/test_myproj.py`:

```python
from src.myproj import create_title_for_text
from myproj.evaluation import TitleEvaluation, evaluate_title

# tabled test for evaluate_title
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
```

This is a tabled test, which means it will run a test for each case in the test_cases list. The original text is "Once upon a time, a dragon lived in a cave.". The evaluation LLM will be given this text and also a a proposed title.

In the first subtest, the title "A dragon tale." is more or less what a good title should be.

In the second subtest, the title is the same as the text, so the title is not creative and not different.

In the third subtest, the title "The dog has a red ball." is has nothing to do with the text.

Run the test with `uv run python -m pytest -v` and it should pass. The `-v` flag will show the parameters of each subtest, which is useful to see the title being evaluated

Now that we know evaluate_title works, we can use it to test create_title_for_text.

Add this test to `tests/test_myproj.py`:

```python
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
```

This test will ask the LLM to create a title for the same text 10 times. This type of check is useful in situations where we high quality results: since the LLM results vary, this test checks that all items in the sample pass the evaluation.

Optionally, the other previous tests can be skipped with `@pytest.mark.skip`, as in:

```python
from src.myproj import TitleEvaluation, create_title_for_text, evaluate_title
import pytest

@pytest.mark.skip
def test_create_title_for_text() -> None:
    result = create_title_for_text("Once upon a time, a dragon lived in a cave.")
    assert len(result.title) > 10
```

Running the test_evaluate_create_title_for_text with `uv run python -m pytest -v` should give a result similar to this:

```bash
tests/test_myproj.py::test_create_title_for_text SKIPPED (unconditional skip)                                                 [ 33%]
tests/test_myproj.py::test_evaluate_title SKIPPED (unconditional skip)                                                        [ 66%]
tests/test_myproj.py::test_evaluate_create_title_for_text SUBPASSED(title='The Tale of the Dragon in the Cave')               [100%]
tests/test_myproj.py::test_evaluate_create_title_for_text SUBPASSED(title='Once Upon a Time: The Tale of a Dragon')           [100%]
tests/test_myproj.py::test_evaluate_create_title_for_text SUBFAILED(title='Once upon a time, a dragon lived in a cave.')      [100%]
tests/test_myproj.py::test_evaluate_create_title_for_text SUBPASSED(title='The Tale of the Dragon in the Cave')               [100%]
tests/test_myproj.py::test_evaluate_create_title_for_text SUBPASSED(title='The Tale of the Cave Dragon')                      [100%]
tests/test_myproj.py::test_evaluate_create_title_for_text SUBPASSED(title='The Dragon in the Cave')                           [100%]
tests/test_myproj.py::test_evaluate_create_title_for_text SUBFAILED(title='Once upon a time, a dragon lived in a cave.')      [100%]
tests/test_myproj.py::test_evaluate_create_title_for_text SUBPASSED(title='Once Upon a Time: The Dragon in the Cave')         [100%]
tests/test_myproj.py::test_evaluate_create_title_for_text SUBPASSED(title='Once Upon a Time: The Tale of a Dragon')           [100%]
tests/test_myproj.py::test_evaluate_create_title_for_text SUBFAILED(title='Once Upon a Time, a Dragon Lived in a Cave')       [100%]
tests/test_myproj.py::test_evaluate_create_title_for_text FAILED                                                              [100%]
```

Here 2 subtests failed because the title was just the same as the text.

For CI/CD pipelines, it may be desired to allow a tolerance for some failures.

The following test shows one way to do it:

```python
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
```
### Comparing different BedRock models

Both LangChain and BedRock are specially well suited to experiment with different models, because they make it easy to switch between them.

BedRock models can be listed with:

```bash
aws bedrock list-foundation-models --by-output-modality TEXT --by-inference-type ON_DEMAND --region us-east-1
```

To see how different models will perform, add a new function to `src/__init__.py`, accepting a model_id parameter:

```python
def create_title_for_text2(text: str, model_id: str) -> TitleForText:
    llm = ChatBedrockConverse(model_id=model_id).with_structured_output(
        schema=TitleForText
    )
    return llm.invoke([
        SystemMessage(content="You will be given a text. Your only task is to create a title for it."),
        HumanMessage(content=text),
    ])
```

Then create this test in `tests/test_myproj.py`:

```python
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
```

Running this test should give a result similar to this:

```bash
tests/test_myproj.py::test_create_title_for_text SKIPPED (unconditional skip)                                          [ 20%]
tests/test_myproj.py::test_evaluate_title SKIPPED (unconditional skip)                                                 [ 40%]
tests/test_myproj.py::test_evaluate_create_title_for_text SKIPPED (unconditional skip)                                 [ 60%]
tests/test_myproj.py::test_evaluate_create_title_for_text_tolerance SKIPPED (unconditional skip)                       [ 80%]
tests/test_myproj.py::test_models SUBPASSED(model_id='amazon.nova-pro-v1:0', title='The Tale of the Dragon in the Cave') [100%]
tests/test_myproj.py::test_models SUBPASSED(model_id='amazon.nova-pro-v1:0', title='The Tale of the Dragon in the Cave') [100%]
tests/test_myproj.py::test_models SUBFAILED(model_id='amazon.nova-lite-v1:0', title='The Dragon in the Cave')          [100%]
tests/test_myproj.py::test_models SUBPASSED(model_id='amazon.nova-lite-v1:0', title='The Dragon in the Cave')          [100%]
tests/test_myproj.py::test_models SUBPASSED(model_id='amazon.nova-micro-v1:0', title="A Dragon's Tale: The Cave Dweller") [100%]
tests/test_myproj.py::test_models SUBPASSED(model_id='amazon.nova-micro-v1:0', title="The Dragon's Cave: A Timeless Tale") [100%]
tests/test_myproj.py::test_models SUBFAILED(model_id='openai.gpt-oss-20b-1:0', title='The Dragon in the Cave')         [100%]
tests/test_myproj.py::test_models SUBPASSED(model_id='openai.gpt-oss-20b-1:0', title="Dragon's Cave Chronicle")        [100%]
tests/test_myproj.py::test_models SUBPASSED(model_id='anthropic.claude-3-sonnet-20240229-v1:0', title="The Dragon's Cave") [100%]
tests/test_myproj.py::test_models SUBPASSED(model_id='anthropic.claude-3-sonnet-20240229-v1:0', title="The Dragon's Cave") [100%]
tests/test_myproj.py::test_models SUBFAILED(model_id='cohere.command-r-v1:0', title='Once upon a time, a dragon lived in a cave.') [100%]
tests/test_myproj.py::test_models SUBFAILED(model_id='cohere.command-r-v1:0', title='Once upon a time, a dragon lived in a cave.') [100%]
tests/test_myproj.py::test_models FAILED                                                                               [100%]
```

From this small sample is hard to draw definitive conclusions about which model is the best, specially since some results look so similar. But this gives an idea of how we can compare different models.

### Conclusion

This blog post has shown the basic steps on how to use pytest, LangChain and BedRock to compare different models, specifically for evaluating LLM outputs.
But this is just the beginning of what can be done.

Here are some ideas on how to move forward:

* Compare different models and prompts for both the evaluation task and the main task.
* Use multiple models simultaneously to evaluate the same title. This can be used to improve accuracy of the evaluation.
* Experiment with different criteria for the evaluation function. For example, the evaluation function sometimes consider "The Dragon's Cave" as a creative title, and sometimes not, so "creativity" may not be objective enough.
* Ask for a grade instead of a boolean when evaluating, then use a threshold to decide if the title is good enough.