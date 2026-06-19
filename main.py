import os

from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

# from tavily import TavilyClient

# tavily = TavilyClient()

# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches over internet
#     Args:
#         query: The query to search for
#     Returns:
#         The search result
#     """
#     print(f"Searching for {query}")
#     # return "Tokyo weather is Sunny"
#     return tavily.search(query=query)


class Source(BaseModel):
    """schema for a source used by the agent"""
    url:str = Field(description="Ther URL of the source")

class AgentResponse(BaseModel):
    """schema for agent response with answer and sources"""
    answer:str = Field(description="The agent's answer to the query")
    sources:List[Source] = Field(default_factory=list, description="list of sources used to answer the query")
    


# llm = ChatOpenAI(base_url="http://localhost:1234/v1")
llm = ChatOpenAI(model="gpt-4o")

tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Find 3 job postings for an ai engineer using langchainin the toronto area on linkedin and list their details"
                )
            ]
        }
        # ,config={"recursion_limit": 15}  
    )
    print(result)


if __name__ == "__main__":
    main()
