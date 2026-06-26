import openai.resources.vector_stores.vector_stores
import os

from operator import itemgetter
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

print("Initializing components ...")

embedding = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"), model='text-embedding-3-small', dimensions=1536) 

llm = ChatOpenAI(api_key=os.getenv("OPENAI_API_KEY"), model='gpt-3.5-turbo')

vectorstore = PineconeVectorStore(
    index_name=os.getenv("INDEX_NAME"), embedding=embedding
    )
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


prompt_template = ChatPromptTemplate.from_template(
    """Answer the qeustion based only on the following context:
    {context}

    Question: {question}

    Provide a detailed answer: """
)

def format_docs(docs):
    return "\n\n".join(document.page_content for document in docs)


# ==============================================================================
# IMPLEMENTATION 1: Retrieval Chain without LCEL (Langchain Expression Language)
# ==============================================================================
def retrieval_chain_without_lcel(query:str):
    """
    Simple retrieval chain without LCEL(Langchain Expression Language)
    Manually retrieves documents, formats them and generates a respponse

    Limitations:
    - Manual step-by-step execution
    - No build-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    # Step 1: Retrive relevant documents
    docs = retriever.invoke(query)

    # Step 2: Format the documents to string
    context = format_docs(docs)

    # Step 3: Format prompt with context and question
    message = prompt_template.format(context=context, question=query)

    # Step 4: Invoke the LLM
    response = llm.invoke(message)

    # Step 5: Return the response
    return response.content

# ===========================================================================
# IMPLEMENTATION 2: Retrieval Chain with LCEL (Langchain Expression Language)
# ===========================================================================
def create_retrieval_chain_with_lcel():
    """
    Creates a retrieval chain using LCEL(Langchain Expression Language)
    Returns a chain that can be invoked with {"question":"...."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator | 
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processin chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debuggin: Langchain provides better observability tools    
    """
    retrieval_chain=(
        RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs )
        | prompt_template | llm | StrOutputParser()
    )
    # retrieval_chain=(
    #     RunnablePassthrough.assign(context=(lambda x: x["question"]) | retriever | format_docs )
    #     | prompt_template | llm | StrOutputParser()
    # )
    # retrieval_chain=(
    #     RunnablePassthrough.assign(context=lambda x: format_docs(retriever.invoke(x["question"])))
    #     | prompt_template | llm | StrOutputParser()
    # )
    return retrieval_chain


if __name__ == '__main__':
    print("Retrieving  ...")

    query = "What is a Pinecone in machine learning?"
    print(f"Question: {query}")

# ===========================================================================
# IMPLEMENTATION 0: Raw LLM invocation (No RAG)")
# ===========================================================================
    # print("\n"+"="*50)
    # print("IMPLEMENTATION 0: Raw LLM invocation (No RAG)")
    # print("="*50)
    # result_raw = llm.invoke([HumanMessage(content=query)])
    # print(f"\nAnswer: {result_raw.content}")

# ==============================================================================
# IMPLEMENTATION 1: Retrieval Chain without LCEL (Langchain Expression Language)
# ==============================================================================
    # print("\n"+"="*50)
    # print("IMPLEMENTATION 1: Simple retrieval chain without LCEL")
    # print("="*50)
    # result_without_lcel = retrieval_chain_without_lcel(query)
    # print(f"\nAnswer: {result_without_lcel}")

    # or a one liner without a function call
    
    # response = llm.invoke(
    #     prompt_template.format(context=format_docs(retriever.invoke(query)), question=query)
    #     )
    # print(f"Answer: {response.content}")

# ===========================================================================
# IMPLEMENTATION 2: Retrieval Chain with LCEL (Langchain Expression Language)
# ===========================================================================
    print("\n"+"="*50)
    print("IMPLEMENTATION 2: Simple retrieval chain with LCEL(Langchain Expression Language)")
    print("="*50)
    chain = create_retrieval_chain_with_lcel()
    response=chain.invoke({"question": query})
    print(f"Answer: {response}")
    