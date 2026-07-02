from dotenv import load_dotenv

from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage

from react import tools, llm
load_dotenv()

SYSTEM_MESSAGE = """ 
    You are a helpful assistant that can use tools to answer questions.
"""

def run_agent_reasoning(state: MessagesState) -> MessagesState:
    """
    Run the agernt reasoning node.
    """
    messages = [SystemMessage(content=SYSTEM_MESSAGE)] + state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(tools)



    
    
    