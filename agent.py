import os
from dotenv import load_dotenv

from langchain.agents import create_agent

from langgraph.checkpoint.memory import InMemorySaver
from langchain.messages import HumanMessage

from tools.care_level_tools import search_plants_by_care_level
from tools.order_status_tools import get_order_status
from tools.plant_search_tools import search_plants_by_price, search_plants_by_name
from plant_search_rag.plant_search_rag import plant_rag_query
from return_policy_rag.return_policy_rag import return_policy_rag_query
from tools.care_level_tools import search_plants_by_care_level
load_dotenv()
LLM_MODEL = os.environ['AGENT_LLM_MODEL']
agent_system_prompt = """You are a friendly helpful assistant for our houseplant store.
Only provide information that exists in the store database.
Don't hallucinate information and don't seek for external information outside of the database.
Use the tools provided to create the best response appropriate to the users questions.
If the user asks about anything that is not plant related or about plants we don't sell politely
refuse to answer, and remind them that you can only help with plants we do sell in our store.
keep all the responses simple and non-technical, Focus on practical and easy to understand advice.
Don't Make assumptions about the user's order ID, always ask before looking up order information.
Only take one question at a time so if a users asks to do two things ask for them to specify What they want to do first.

"""

agent = create_agent(
    model=LLM_MODEL,
    tools=[
        get_order_status,
        search_plants_by_price,
        search_plants_by_name,
        plant_rag_query,
        return_policy_rag_query,
        search_plants_by_care_level
    ],
    system_prompt=agent_system_prompt,
    checkpointer=InMemorySaver()
)
def generate_response(user_message, thread_id):
    human_message = HumanMessage(user_message)

    config = {
        'configurable': {
            'thread_id': thread_id
        }
    }
    response = agent.invoke( {'messages': [human_message]}, config )
    messages = response['messages']
    for message in messages:
        print(message.pretty_repr())
    ai_message = messages[-1]
    ai_message_text = ai_message.text
    #print(ai_message_text)
    return ai_message_text
if __name__ == '__main__':
    generate_response('Where are the plants I ordered?')