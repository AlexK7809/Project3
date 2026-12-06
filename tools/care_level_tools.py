import os
from dotenv import load_dotenv
import requests
from langchain.tools import tool

load_dotenv()
BASE_API_URL = os.environ['BASE_API_URL']

care_level_tool_description = """ Return a list of plants with the name, price, and descriptions that have the matching care level.
The three care levels are "easy" "medium" "difficult". The returned list must only have plants that match the care level that was provided.

"""
@tool(description=care_level_tool_description)
def search_plants_by_care_level(care_level: str) -> list | str:
    url = f'{BASE_API_URL}/search/care?care_level={care_level}'
    query = {'care_level':care_level}
    response = requests.get(url, query)
    if response.status_code != 200:
        return {' error': 'Error calling care level search'}
    else:
        return response.json()
