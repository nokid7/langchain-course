from langchain_community.document_loaders import azure_blob_storage_container
import asyncio
import os
import ssl
from typing import Any, Dict, List

import certifi
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap
from langchain_text_splitters import RecursiveCharacterTextSplitter

from logger import (Colors, log_error, log_header, log_info, log_success,
                    log_warning)

load_dotenv()

# Configure SSL context to use certifi certificates
# This is needed to fix SSL certificate verification errors
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


embedding = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=True,
    chunk_size=50,
    retry_min_seconds=10,
)


vectorstore = PineconeVectorStore(
    index_name=os.getenv("INDEX_NAME"), embedding=embedding
)

# tavily_extract = TavilyExtract()
# tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()


async def index_documents_async(documents: List[Document],batch_size:int = 50):
    """"Index documents in batches asynchronusly"""
    log_header("VECTOR STORAGE PHASE")
    log_info(f"Vectorstore Indexing: Preparing to add {len(documents)} documents to the vector store", Colors.DARKCYAN)


    batches = [
        documents[i:i + batch_size] for i in range(0, len(documents),batch_size)
    ]
    log_info(f" VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each.")

    async def add_batch(batch: List[Document],batch_num: int):
        try:
            await vectorstore.aadd_documents(batch)
            log_success(f"VectoreStore Indexing: Successfully added batch {batch_num}/{len(batches)} {len(batch)} docuemnts")
        except Exception as e:
            log_error(f"VectoreStore Index: Failed to add batch {batch_num}: {e}")
            return False
        return True

    tasks = [add_batch(batch, i+1) for i,batch in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    successful = sum(1 for result in results if result is True)
    if successful == len(batches):
        log_success(f"VectorStore Indexing: All bathces processed succcessfully. {successful}/{len(batches)}")
    else:
        log_warning(f"VectorStore Indexing: Only {successful}/{len(batches)} batches processed successfully")


    

async def main():
    """Main async funciton to orchastrate the entire process."""
    log_header("STARTING DOCUMENTATION INGESTION PIPELINE")

    log_info(
        "   TaviilyCrawl: Staring to Crawl documentation from https://python.langchain.com/",
        Colors.PURPLE
    )

    res = tavily_crawl.invoke(
        {
            "url": "https://python.langchain.com/", 
            "max_depth":3, 
            "extract_depth":"advanced"
        }
    )
    all_documents = [Document(page_content=result["raw_content"], metadata={"source":result['url']}) for result in res["results"]]

    log_success(
        "   TaviilyCrawl: Successfully Crawled documentation from https://python.langchain.com/"
    )
    
    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
        f"   Text Splitter: Processing {len(all_documents)} documents with 4000 chunk size and 200 overlap",
        Colors.YELLOW,
        )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_documents)

    log_success(
        f"   Text Splitter: Sucessfully split {len(all_documents)} documents into {len(splitted_docs)} chunks"
        )

    await index_documents_async(splitted_docs, batch_size=500)

    log_header("PIPELINE COMPLETED")
    log_info("Documentation ingestion pipeline completed successfully")
    log_info("Summary:",Colors.BOLD)
    log_info(f"   - URLs mapped: {len(res["results"])} documents crawled.")
    log_info(f"   - Documents extracted: {len(all_documents)}.")
    log_info(f"   - Chunks created: {len(splitted_docs)} chunks indexed.")
    


if __name__ == "__main__":
    print("Ingesting...")
    asyncio.run(main())
