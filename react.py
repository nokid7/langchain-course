from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

load_dotenv()


@tool
def triple(num: float) -> float:
    """
    Param num: a number to triple
    Returns: the input number times 3
    """
    return num * 3


tools = [TavilySearch(max_results=3), triple]

llm = ChatOpenAI(model="gemma-4-e4b", base_url="http://192.168.18.2:1234/v1/", temperature=0).bind_tools(tools)
