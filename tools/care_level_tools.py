import os
from dotenv import load_dotenv
import requests
from langchain.tools import tool

load_dotenv()
BASE_API_URL = os.environ['BASE_API_URL']

care_level_tool_description ="""
"""
@tool(description=care_level_tool_description)
def search_plants_by_care_level():
    url = f"{BASE_API_URL}/search/care"
    response = requests.get(url)
    if response.status_code != 200:
        return {' error': 'Error calling care level search'}
    else:
        return response.json()

