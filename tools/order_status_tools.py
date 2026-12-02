import os
from dotenv import load_dotenv
import requests
from langchain.tools import tool
load_dotenv()
BASE_API_URL = os.environ["BASE_API_URL"]

order_status_tool_description = """Return the order status for the given order ID.
Returns a dictionary with the products ordered, the price and quantity of each, the order data, amd the order status - 
processing, shipped, delivered, returned. If the order has been delivered or returned, the delivery date will be included
If there is a problem getting the order details, a dictionary with one key 'error' Will be returned.
"""

#Showing agent that this function is a tool
@tool(description=order_status_tool_description)
def get_order_status(order_id: int) -> dict:
    url = f"{BASE_API_URL}/orders/status/{order_id}"
    response = requests.get(url)
    if response.status_code != 200:
        return {' error': 'Error calling order status API'}
    else:
        return response.json()
if __name__ == "__main__":
    resp = get_order_status(234)
    print(resp)