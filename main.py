
from typing import TypedDict, Annotated
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from chains import reflection_chain, generation_chain

class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

REFLECT = "reflect"
GENERATE = "generate"

def reflection_node(state: MessageGraph):
    return {"messages":[reflection_chain.invoke({"messages":state["messages"]})]}

def generation_node(state: MessageGraph):
    res = generation_chain.invoke({"messages":state["messages"]})
    return {"messages":[HumanMessage(content=res.content)]}

def should_continue(state: MessageGraph):
    if len(state["messages"]) > 6:
        return END
    return REFLECT

builder = StateGraph(MessageGraph)

builder.add_node(REFLECT, reflection_node)
builder.add_node(GENERATE, generation_node)
builder.set_entry_point(GENERATE)
builder.add_conditional_edges(GENERATE, should_continue, {REFLECT: REFLECT, END: END})
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
# graph.get_graph().draw_mermaid_png(output_file_path="graph.png")
# graph.get_graph().print_ascii()



if __name__ == "__main__":
    print("Hello LangGraph")
    input = HumanMessage(content="""
        Make this tweet better:
        I want to make it clear to the world that I'm in the persute of enlightenment. I believe that our ancestors
        had senses or a deeper understanding of the universe that we are yet to rediscover again.
        
    """) 
    response = graph.invoke({"messages":[input]})
    print(response["messages"][-1].content)   