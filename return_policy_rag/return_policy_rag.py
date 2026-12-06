import json
import os
from dotenv import load_dotenv
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import tool
from tenacity import retry_unless_exception_type

load_dotenv()

EMBEDDING_MODEL = os.environ['EMBEDDING_MODEL']
RAG_LLM_MODEL = os.environ['RAG_LLM_MODEL']

directory = Path(__file__).resolve().parent
return_policy_document = os.path.join(directory, 'return_policy_document.md')

return_rag_system_prompt = """ Answer the customer's question using only the return policy document.
if the customers question is related to refunds, returns but can't be answered from the context,
then direct the customer to our customer support team.
If the question is not related to returns and refunds, then respond with "I can't answer that".
Don't hallucinate return policies only generate responses using the
return policy document 
Don't Create new information that is not apart of the return policy document.
Don't List the order ID's the customer must send theirs to continue with the return/refund process.

"""
return_rag_tool_docstring = """Answers customer questions about returns and refunds for plants and our return policies
and refund policies.
If the customer question is related to returns and refunds but can't be answered by this tool, it will direct the
 customer to the customer support team. If the question is not related to returns and refunds it will return 'I can't answer that'.

"""
def create_retriever(generate_embeddings=False):
    gemini_embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    collection_name = 'return_policy_documents'
    persist_directory = os.path.join(directory, 'return_policy_embeddings')

    if generate_embeddings:
        with open(return_policy_document) as file:
            policy_document = file.read()
        headers_to_split_on = [
            ('#', 'Header 1'),
            ('##', 'Header 2'),
        ]
        markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on)
        documents = markdown_splitter.split_text(policy_document)

        vector_store = Chroma.from_documents(
            collection_name=collection_name,
            documents=documents,
            embedding=gemini_embeddings,
            persist_directory=persist_directory
        )
    else:
        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=gemini_embeddings,
            persist_directory=persist_directory
        )
    #query = 'One of the plants was broken when it arrived'
    #results = vector_store.similarity_search(query,k=3)
    #for res in results:
        #print(res)

    retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': 3})
    return retriever

def create_rag_chain(retriever):
    rag_prompt = PromptTemplate(
        template="""{instructions}
        
        Use this context to answer the question
        {context}
        
        Customer question:
        {question}
        
        Response:
        """,
        input_variables=['instructions','context','question']

    )
    llm = ChatGoogleGenerativeAI(model=RAG_LLM_MODEL, temperature=0.2)
    plant_return_rag_chain = (
        {
            'instructions': lambda x: return_rag_system_prompt,
            'context': retriever,
            'question': RunnablePassthrough()
        }
        | rag_prompt
        | llm
        |StrOutputParser()
    )
    return plant_return_rag_chain


retriever = create_retriever(False)
return_rag_chain = create_rag_chain(retriever)
@tool(description=return_rag_tool_docstring)
def return_policy_rag_query(query: str) -> str :
    return return_rag_chain.invoke(query)
if __name__ == '__main__':
    create_retriever(True)
