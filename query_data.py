import argparse
import os

# from dataclasses import dataclass
from langchain_community.vectorstores import Chroma
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings, OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""
api_key = os.getenv("AZURE_OPENAI_API_KEY_EMBEDDINGS")


def main():
    # Prepare the DB.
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

    # Search the DB.
    results = vector_store.similarity_search_with_relevance_scores(query_text, k=3)
    if len(results) == 0 or results[0][1] < 0.7:
        print(f"Unable to find matching results.")
        return

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    print(prompt)

    model = AzureChatOpenAI(
        model="gpt-5",
    )
    response_text = model.predict(prompt)

    sources = [doc.metadata.get("source", None) for doc, _score in results]
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)


if __name__ == "__main__":
    query_text = "ai là cầu thủ yếu nhất hàng công đội trẻ?"
    main()
