from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import os
import shutil
import openai
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.conversions.common_types import VectorParams

# Load environment variables. Assumes that project contains .env file with API keys
load_dotenv()
openai.api_key = os.getenv("AZURE_OPENAI_API_KEY")

CHROMA_PATH = "chroma"
DATA_PATH = "data"


def main():
    generate_data_store()


def generate_data_store():
    documents = load_documents()
    chunks = split_text(documents)
    save_to_db(chunks)


def load_documents():
    loader = DirectoryLoader(DATA_PATH, glob="FCAE_INFO.xlsx")
    documents = loader.load()
    return documents


def split_text(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")

    return chunks


def save_to_db(chunks: list[Document]):
    # Create a new DB from the documents.
    url = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    embeddings = AzureOpenAIEmbeddings(
        deployment="text-embedding-ada-002",
        model="text-embedding-ada-002",
        azure_endpoint="https://aif-zeu2-rd-dev.cognitiveservices.azure.com",
        api_key=os.getenv("AZURE_OPENAI_API_KEY_EMBEDDINGS"),
        openai_api_version="2023-05-15",
    )
    client = QdrantClient(
        url=url,
        prefer_grpc=True,
        api_key=os.getenv("QDRANT_API_KEY"),
    )
    vector_store = QdrantVectorStore(
        client=client,
        collection_name="langchain_rag_tutorial",
        embedding=embeddings,
    )
    vector_store.add_documents(chunks)

    print(f"Saved {len(chunks)} chunks to QDRANT.")


if __name__ == "__main__":
    main()
