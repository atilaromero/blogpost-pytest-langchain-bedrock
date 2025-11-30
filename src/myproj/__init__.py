from langchain_aws import ChatBedrockConverse
from langchain_core.messages import SystemMessage, HumanMessage


def hello_world():
    llm = ChatBedrockConverse(model_id="amazon.nova-pro-v1:0")
    return llm.invoke([
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Hello, how are you?"),
    ])
