import os

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

# llm = ChatOpenAI(base_url="http://localhost:1234/v1")
llm = ChatOpenAI(model="gpt-5")

tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools)


def main():
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Search for 3 job postings for an ai engineer using langchainin the toronto area on linkedin and list their details"
                )
            ]
        }
    )
    print(result)


if __name__ == "__main__":
    main()
