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


def create_title_for_text2(text: str, model_id: str) -> TitleForText:
    llm = ChatBedrockConverse(model_id=model_id).with_structured_output(
        schema=TitleForText
    )
    return llm.invoke([
        SystemMessage(content="You will be given a text. Your only task is to create a title for it."),
        HumanMessage(content=text),
    ])