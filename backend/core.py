import os
from typing import List,Dict, Any
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings

load_dotenv()

EMBEDDING_MODEL = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = PineconeVectorStore(
    index_name=os.getenv("INDEX_NAME"),
    embedding=EMBEDDING_MODEL,
)
    
model = init_chat_model(model="gpt-4.1", model_provider="openai")

@tool(response_format="content_and_artifact")
def retrieve_context(query:str):
    """Retrieve relevant documentation to help answer user queries about LangChain."""
    # Retrieve top 4 most similar document chunks
    retrieved_docs = vectorstore.as_retriever().invoke(query, k=4)
    serialized = "\n\n".join((f"Source: {doc.metadata.get('source','Unknow')}\n\nContent:{doc.page_content} ") for doc in retrieved_docs)

    return serialized, retrieved_docs
    

def run_llm(query:str)-> Dict[str,Any]:
    """
    Run the RAG pipeline to answer a query using retrieved documentation.

    Args:
        query: The user's question
    Returns:
        Dictionary Containing:
            - answer: The LLM's generated answer
            - context: List of retrieved documents
    """
    system_prmpt= (
        "You are a helpful AI assitant that answers questions anout LangChain documentation."
        "You have access to a tool that retrieves relevant documentation"
        "Use the tool to find relevant information before answering questions."
        "Always cite the sources you use in your answers."
        "If you cannnot find the answer in the retrieved documentation, say so.")
    
    agent = create_agent(model, tools=[retrieve_context], system_prompt=system_prmpt)

    message = [{"role":"user","content": query}]

    response = agent.invoke({"message": message})

    
    answer = response["messages"][-1].content
    
    context_docs = []
    for message in response["messages"]:
        # Check if this is a ToolMessage with artifact
        if isinstance(message, ToolMessage) and hasattr(message,"artifact"):
            # The artifacts should contain the list of Document objects
            if isinstance(message.artifact, list):
                context_docs.extend(message.artifact)
    return {"answer": answer, "context": context_docs}

if __name__=="__main__":
    response = run_llm(query="What is the deep agent?")
    print(response)