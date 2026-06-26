import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
 

load_dotenv()

if __name__ == '__main__':
    print("Ingesting...")
    # print(os.environ['PINECONE_API_KEY'])
    loader = TextLoader('./mediumblog1.txt')
    document = loader.load()

    # print(len(document))
    # print(document[0])

    print("Splitting ...........")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(document)
    print(f"Created {len(texts)} chunks")
    

    embedding = OpenAIEmbeddings(api_key=os.getenv('OPENAI_API_KEY'), model='text-embedding-3-small',dimensions=1536)
    

    print("Ingesting .....")
    PineconeVectorStore.from_documents(texts, embedding=embedding, index_name=os.getenv('INDEX_NAME'))
    print("Finished")

    