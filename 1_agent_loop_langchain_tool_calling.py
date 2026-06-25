# from httpx._transports.base import A
from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 5
MODEL = "gemma-4-e4b"


# --- Tools (LangChain @tool decorator)  ---


@tool
def get_product_price(product: str) -> float:
    """Look up the price of the product in the catalog."""
    print(f"    >>>Executing get_product_price for {product}")
    prices = {"iphone": 1000.00, "macbook": 2000.00, "airpods": 200.00}
    return prices.get(product.lower(), 0.0)


# @tool
# def check_stock(product: str) -> bool:
#     """Check if the product is in stock."""
#     print(f"    >>>Executing check_stock for {product}")
#     stock = {"iphone": True, "macbook": False, "airpods": True}
#     return stock.get(product.lower(), False)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount to a price based on the tier and return the final price. The discount tier should be one of gold, silver, or bronze."""
    print(f"    >>>Executing apply_discount for {price} with tier {discount_tier}")
    discount_percentage = {"gold": 23, "silver": 12, "bronze": 5}
    discount = discount_percentage.get(discount_tier.lower(), 0)
    return round(price * (1 - discount / 100), 2)


# ---  Agent Loop   ---
@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {tool.name: tool for tool in tools}
    llm = init_chat_model(
        f"openai:{MODEL}", temperature=0, base_url="http://localhost:1234/v1"
    )
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content="You are a helpful shopping assistant. "
            "You have access to a product atalog tool "
            "and a discount tool. \n\n"
            "STRICT RULES - You must follow these exactly:\n "
            "1. NEVER guess or assume any product price. "
            "2. Only call apply_discount AFTER you have received a "
            "price for get_product_price. Pass the exact price "
            "returned by get_product_price. DO NOT pass a made-up number. \n"
            "3. NEVER calculate discounts yourself using math. "
            "Always use the apply_discount tool. "
            "4. If the user does not specify a discount tier, "
            "ask them which tier to use - DO NOT assume one"
        ),
        HumanMessage(content=question),
    ]

    for i in range(MAX_ITERATIONS):
        print(f"\n--- ITERATION {i+1} ---")
        print()
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content
        tool_name = tool_calls[0].get("name")
        tool_args = tool_calls[0].get("args", {})
        tool_call_id = tool_calls[0].get("id")

        print(f"    [Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} is not recognized")

        observation = tool_to_use.invoke(tool_args)

        print(f"     [Tool Result] {observation}")
        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )
    print("\n maximum iteration reached")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent  (.binding tools)")
    print()
    run_agent("What is the price of an iphone after applying a siilver discount?")
