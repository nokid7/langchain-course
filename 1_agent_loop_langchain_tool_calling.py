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
def apply_discount(price: float, discount_tier:str)->float:
    """Apply a discount to a price based on the tier and return the final price."""
    print(f"    >>>Executing apply_discount for {price} with tier {discount_tier}")
    discount_percentage = {"gold":23,"silver":12,"bronze":5}
    discount = discount_percentage.get(discount_tier.lower(),0)
    return round(price*(1-discount/100),2)
    

# ---  Agent Loop   ---
@traceable(name="LangChain Agent Loop")
def run_agent(question:str):
    pass

if __name__=="__main__":
    print("Hello LangChain Agent  (.binding tools)")
    print()
    run_agent("What is the price of an iphone after applying a gold discount?")
