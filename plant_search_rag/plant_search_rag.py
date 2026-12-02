import json
import os
from dotenv import load_dotenv
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import tool

load_dotenv()

EMBEDDING_MODEL = os.environ['EMBEDDING_MODEL']
RAG_LLM_MODEL = os.environ['RAG_LLM_MODEL']

directory = Path(__file__).resolve().parent # Directory this file is in
plant_database_file = os.path.join(directory, 'plants.json')
#guides behavior of rag chain
plant_rag_system_prompt = """ Answer the customer question using only the information provided in the context.
If the context doesn't provide enough information to answer the question, reply with 'I don't know'.
If the customer question does not relate to house plants or house plant topics, reply that you can only answer questions about 
house plants.
"""
#explains to agent what this tool does
plant_rag_tool_docstring = """Answers general questions about plant care, plant attributes
for plants we sell. And, find plants that match customer requirements in light, humidity, temperature, water requirements,
scientific name, or care tips. If the answer can't be provided, 'I don't know' will be returned. """
#takes json object to string
def plant_json_to_text(plant):

    return f"""
    Plant name: {plant['name']} 
    Description: {plant['description']} 
    Scientific name: {plant['scientific_name']}
    Care, light levels: {plant['care']['light']}
    Care, water needs: {plant['care']['water']}
    Care, soil: {plant['care']['soil']}
    Care, prefered temperature and humidity: {plant['care']['temperature_and_humidity']}
    Care, tips: {plant['care']['tips']}
    """

# if there is no data load the plant database file and put the text to string and create a document for each text and put it in a vector
def create_retriever(generate_embeddings=False):
    collection_name = 'plant_details'
    persist_directory = os.path.join(directory, 'plant_embeddings')

    gemini_embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    if generate_embeddings:

        data = json.load(open(plant_database_file))
        texts = [plant_json_to_text(plant) for plant in data]
        documents = [Document(page_content=text) for text in texts]
        vector_store = Chroma.from_documents(
            collection_name=collection_name,
            documents=documents,
            embedding=gemini_embeddings,
            persist_directory=persist_directory
        )
    else:#load existing embeddings
        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=gemini_embeddings,
            persist_directory=persist_directory
        )

    #query = 'What is a good plant for a sunny window?'
    #results = vector_store.max_marginal_relevance_search(query, k=5)
    #for res in results:
        #print(res)

    #mmr favors range of documents relevant to question fetch_k = pick this many documents, k = pick this number from selection
    retriever = vector_store.as_retriever(search_type='mmr',search_kwargs={'k': 5, 'fetch_k' : 15})
    return retriever
def create_rag_chain(retriever):
    rag_prompt = PromptTemplate(
        template="""{instructions}
        
        use this context to answer the question
        
        {context}
        
        Customer Question:
        
        {question}
        
        Response:
        """,
        input_variables=['instructions','context','question']
    )

    llm = ChatGoogleGenerativeAI(model=RAG_LLM_MODEL, temperature=0.5)
    plant_rag_chain = (
        {
            'instructions' : lambda x: plant_rag_system_prompt,
            'context': retriever,
            'question': RunnablePassthrough()
        }
        | rag_prompt
        | llm
        |StrOutputParser()
    )#LCEL
    return plant_rag_chain

retriever = create_retriever(False)
plant_rag_chain = create_rag_chain(retriever)

@tool(description=plant_rag_tool_docstring)
def plant_rag_query(query: str) -> str:
    return plant_rag_chain.invoke(query)
if __name__ == '__main__':
    #create_retriever(True)
    query = 'What is a nice plant with colorful leaves?'
    rag_result = plant_rag_chain.invoke(query)
    print(rag_result)