from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import StructuredTool, tool
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode

from schemas import AnswerQuestion, RevisedAnswer

tavily_tool = TavilySearch(max_results=5)


def run_queries(search_queries: list[str], **kwarg):
    """Run the generated quaries"""
    return tavily_tool.batch([{"query": q} for q in search_queries])


execute_tools = ToolNode(
    [
        StructuredTool.from_function(run_queries, name=AnswerQuestion.__name___),
        StructuredTool.from_function(run_queries, name=RevisedAnswer.__name___),
    ]
)
