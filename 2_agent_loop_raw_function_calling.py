from dotenv import load_dotenv

load_dotenv()

# from langchain.chat_models import init_chat_model
# from langchain.tools import tool
# from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
import ollama
from langsmith import traceable

MAX_ITERATIONS = 5
# MODEL = "gemma-4-e4b"
MODEL = "qwen3:1.7b"


# --- Tools (LangChain @tool decorator)  ---


@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """Look up the price of the product in the catalog."""
    print(f"    >>>Executing get_product_price for {product}")
    prices = {"iphone": 1000.00, "macbook": 2000.00, "airpods": 200.00}
    return prices.get(product.lower(), 0.0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount to a price based on the tier and return the final price. The discount tier should be one of gold, silver, or bronze."""
    print(f"    >>>Executing apply_discount for {price} with tier {discount_tier}")
    discount_percentage = {"gold": 23, "silver": 12, "bronze": 5}
    discount = discount_percentage.get(discount_tier.lower(), 0)
    return round(price * (1 - discount / 100), 2)


# Difference 2: Without @tool, we must MANUALLY define the JSON schema for each function.
# This is exactly what langChain @tool decorator does for us automatically from the function's type hints and docstrings

tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of the product in the catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "The name of the product to look up the price for e.g. 'iphone', 'macbook', 'airpods'",
                    }
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount to a price based on the tier and return the final price. The discount tier should be one of gold, silver, or bronze.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number", "description": "The original price"},
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier to apply. Must be one of 'gold', 'silver', or 'bronze'",
                    },
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
]


# -- Helper: Traced Ollama call --
# Difference 3: Without LangChain, we must manually trace LLM calls for LangSmith
@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(messages: list):
    return ollama.chat(model=MODEL, messages=messages, tools=tools_for_llm)

# ---  Agent Loop   ---
@traceable(name="Ollama Agent Loop")
def run_agent(question: str):
    # tools = [get_product_price, apply_discount]
    tools_dict = {"get_product_price":get_product_price,"apply_discount":apply_discount}


    messages = [
        {
            "role":"system",
            "content":("You are a helpful shopping assistant. "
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
            "ask them which tier to use - DO NOT assume one")
        }
    ,
        {
            "role": "user", "content": question
        }
        
    ]

    for i in range(MAX_ITERATIONS):
        print(f"\n--- ITERATION {i+1} ---")
        print()
        
 
        #Difference 5: call ollama.chat() directly instead of llm_with_tools.invoke()
        response = ollama_chat_traced(messages)
        ai_message = response.get("message", {})
     

        tool_calls = ai_message.get("tool_calls",[])

        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        tool_call = tool_calls[0]

        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments

        # tool_call_id = tool_calls[0].get("id")

        print(f"    [Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} is not recognized")

        observation = tool_to_use(**tool_args)

        print(f"     [Tool Result] {observation}")
        messages.append(ai_message)
        messages.append(
           {"role":"tool","content":str(observation)}
        )
    print("\n maximum iteration reached")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent  (.binding tools)")
    print()
    run_agent("What is the price of an iphone after applying a siilver discount?")
