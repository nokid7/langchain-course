from dotenv import load_dotenv

load_dotenv()
from typing import Literal

from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from langgraph.graph import StateGraph, END, START, MessagesState

from chain import  first_responder, revisor
from tool_executor import execute_tools


MAX_ITERATIONS = 2


def draft_node(state:MessagesState):
    response = first_responder.invoke({"messages":state["messages"]})
    return {"messages": [response]}


def revise_node(state: MessagesState):
    response = revisor.invoke({"messages":state["messages"]})
    return {"messages":[response]}

def event_loop(state: MessagesState) -> Literal["execute_tools",END]:
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state["messages"])
    if count_tool_visits >= MAX_ITERATIONS:
        return END
    return "execute_tools"

builder = StateGraph(MessagesState)
builder.add_node("draft",draft_node)
builder.add_node("revise",revise_node)
builder.add_node("execute_tools",execute_tools)
builder.add_edge(START,"draft")
builder.add_edge("draft","execute_tools")
builder.add_edge("execute_tools","revise")
builder.add_conditional_edges("revise",event_loop,["execute_tools",END])

workflow = builder.compile()
workflow.get_graph().draw_mermaid_png(output_file_path="graph.png")


res = workflow.invoke({"messages":[HumanMessage(content="How can AI help disabled people?")]})
last_message = res["messages"][-1]
if isinstance(last_message, AIMessage) and last_message.tool_calls:
    print("Tool calls found:", last_message.tool_calls[0]["args"]["answer"])

# if __name__ == "__main__":
#     print("Hello Reflexion Agent!")
