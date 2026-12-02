import os
from dotenv import load_dotenv
import requests
from langchain.tools import tool

load_dotenv()
BASE_API_URL = os.environ['BASE_API_URL']

search_plants_by_price_tool_description = """Provide a min_price and/or a max_price.
Returns a list of all matching plants and their prices, description, scientific name,
care needs, within the given price range. Will return a string error message if error calling function"""
@tool(description=search_plants_by_price_tool_description)
def search_plants_by_price(query: dict) -> list | str:
    url = f'{BASE_API_URL}/search/price'
    response = requests.get(url)
    if response.status_code != 200:
        return 'Error calling plant price search API'
    else:
        return response.json()
search_plants_by_name_tool_description = """Provide a plant name, return a list of all plants and their prices, description, scientific name,
care needs; whose contains the name entered. Make partial matches, is not case sensitive e.g. "bird" matches "Bird of paradise".
 Will return a string error message if error calling function"""
@tool(description=search_plants_by_name_tool_description)
def search_plants_by_name(name: dict) -> list | str:
    url = f'{BASE_API_URL}/search/name'
    query = {'name': name}
    response = requests.get(url, query)
    if response.status_code != 200:
        return 'Error calling plant name search'
    else:
        return response.json()

if __name__ == '__main__':
    #print(search_plants_by_price({'min_price':20, 'max_price':40}))
    print(search_plants_by_name('bird'))