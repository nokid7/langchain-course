
import re
import inspect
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
    price = float(price)
    discount_percentage = {"gold": 23, "silver": 12, "bronze": 5}
    discount = discount_percentage.get(discount_tier.lower(), 0)
    return round(price * (1 - discount / 100), 2)



tools = {"get_product_price":get_product_price,"apply_discount":apply_discount}

def get_tool_description(tools_dict):
    """extract list of tool description for an LLM """
    descriptions = []
    for tool_name,func in tools_dict.items():
        # __wrapped__ bypasses decorator wrappers
        original_func = getattr(func, "__wrapped__", func)
        signiture = inspect.signature(original_func)
        docstring = inspect.getdoc(original_func) 
        # if not docstring:
        #     docstring = original_func.__doc__
        descriptions.append(f"{tool_name}{signiture} - {docstring}")
    return "\n\n".join(descriptions)    

tool_descriptions = get_tool_description(tools)
tool_names = ", ".join(tools.keys())

react_prompt = f"""
STRICT RULES — you must follow these exactly:
1. NEVER guess or assume any product price. You MUST call get_product_price first to get the real price.
2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price — do NOT pass a made-up number.
3. NEVER calculate discounts yourself using math. Always use the apply_discount tool.
4. If the user does not specify a discount tier, ask them which tier to use — do NOT assume one.

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action, as comma separated values
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:

 """
# -- Helper: Traced Ollama call --
# Difference 3: Without LangChain, we must manually trace LLM calls for LangSmith
@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(model, messages, options):
    return ollama.chat(model=model, messages=messages, options=options)

# ---  Agent Loop   ---
@traceable(name="Ollama Agent Loop")
def run_agent(question: str):
    print("Question: ", question)
    print("=" * 50)

    prompt = react_prompt.format(question=question)
    scratch_pad = ""

    for i in range(MAX_ITERATIONS):
        print(f"\n--- ITERATION {i+1} ---")
        print()
        
        full_prompt = prompt + scratch_pad 
 
        #Difference 5: call ollama.chat() directly instead of llm_with_tools.invoke()
        response = ollama_chat_traced(
            model=MODEL, 
            messages=[{"role": "user", "content": full_prompt}],
            options={"stop":["\nObservation"], "temperature":0}
        )

        output = response.get("message").content
        print(output)
        final_answer_match = re.search(r"Final Answer:\s*(.*)",output)
        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print("\n" + "=" * 50)
            print(f"Final Answer: {final_answer}")
            return final_answer      

        action_match = re.search(r"Action:\s*(.+)",output)
        action_input_match = re.search(r"Action Input:\s*(.*)", output)

        if not action_match or not action_input_match:
            print("[Parsing] ERROR: Could not parse Action/Action Input from LLM output")
            break

        
        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()


        raw_arg = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=",1)[-1].strip().strip("'\"") for x in raw_arg]

        print(f"   [Tool Executing] {tool_name}({args})")
        if tool_name not in tools:
            print(f"\n[Error] Tool {tool_name} not found")
            observation = f"Error: Tool {tool_name} not found. Available tools: {tool_names}"
        else:
            observation = str(tools[tool_name](*args))
        
        print(f"     [Tool Result] {observation}")

        scratch_pad += f"{output}\nObservation: {observation}\nThought:"
            

    print("\n maximum iteration reached")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent  (.binding tools)")
    print()
    run_agent("What is the price of an iphone after applying a siilver discount?")
