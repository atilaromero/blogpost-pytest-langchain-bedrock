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