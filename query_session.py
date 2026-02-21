import os
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple

from dotenv import load_dotenv

from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationSummaryMemory
from langchain.prompts import PromptTemplate
from langchain.schema import AIMessage, HumanMessage, SystemMessage


DEFAULT_COLLECTION = "langchain_rag_tutorial"
SESSION_DIR = "sessions"

# Template used to answer with retrieved context only
QA_TEMPLATE = """
You are a helpful assistant. Answer the question using ONLY the context below. If the answer
is not contained in the context, retrieve from model knowledge but clearly state that the answer is based on model knowledge and not retrieved context.

Format your response in Markdown. When you include code examples, wrap them in triple backticks
with the appropriate language tag (e.g., ```python).

Context:
{context}

Question: {question}
"""

# Template to rewrite follow-up questions into standalone questions
CONDENSE_QUESTION_TEMPLATE = """
Given the following conversation and a follow up question, rephrase the follow up question to be a
standalone question in the same language.

Chat History:
{chat_history}

Follow Up Input: {question}
Standalone Question:
"""


def load_env(env_path: Optional[str] = None) -> None:
    """Load environment variables from a .env style file.

    Prefers `.env_chat` if present; falls back to `.env`.
    """
    if env_path and os.path.exists(env_path):
        load_dotenv(dotenv_path=env_path)
        return

    # Try .env_chat first for chat-specific settings
    if os.path.exists(".env_chat"):
        load_dotenv(dotenv_path=".env_chat")
    # Also load a generic .env (does not override existing vars)
    load_dotenv()


def build_vectorstore(collection: str) -> QdrantVectorStore:
    url = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url or not api_key:
        raise RuntimeError(
            "Missing Qdrant configuration: set QDRANT_CLUSTER_ENDPOINT and QDRANT_API_KEY"
        )

    embeddings = AzureOpenAIEmbeddings(
        deployment="text-embedding-ada-002",
        model="text-embedding-ada-002",
        azure_endpoint="https://aif-zeu2-rd-dev.cognitiveservices.azure.com",
        api_key=os.getenv("AZURE_OPENAI_API_KEY_EMBEDDINGS"),
        openai_api_version="2023-05-15",
    )

    client = QdrantClient(url=url, prefer_grpc=True, api_key=api_key)

    return QdrantVectorStore(
        client=client, collection_name=collection, embedding=embeddings
    )


# Use AzureChatOpenAI directly; configuration comes from environment


def build_chain(
    vectorstore: QdrantVectorStore, k: int = 3, memory: Optional[ConversationSummaryMemory] = None
) -> ConversationalRetrievalChain:
    llm = AzureChatOpenAI(model="gpt-5")

    # Use a score threshold so we can detect lack of relevant context and fall back
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": k, "score_threshold": 0.7},
    )

    if memory is None:
        memory = ConversationSummaryMemory(
            llm=AzureChatOpenAI(model="gpt-5"),
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )

    qa_prompt = PromptTemplate(
        input_variables=["context", "question"], template=QA_TEMPLATE
    )
    condense_prompt = PromptTemplate(
        input_variables=["chat_history", "question"],
        template=CONDENSE_QUESTION_TEMPLATE,
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        condense_question_prompt=condense_prompt,
        combine_docs_chain_kwargs={"prompt": qa_prompt},
        return_source_documents=True,
        verbose=False,
    )
    return chain


def format_sources(docs: List) -> str:
    if not docs:
        return ""
    unique_sources = []
    for d in docs:
        src = d.metadata.get("source") or d.metadata.get("path") or "unknown"
        if src not in unique_sources:
            unique_sources.append(src)
    return ", ".join(unique_sources)


def ensure_session_dir() -> Path:
    p = Path(SESSION_DIR)
    p.mkdir(parents=True, exist_ok=True)
    return p


def session_path(session_id: str) -> Path:
    return ensure_session_dir() / f"{session_id}.json"


def load_session(session_id: str) -> List[dict]:
    path = session_path(session_id)
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("messages", [])
    except Exception:
        return []


def save_session(session_id: str, messages: List[dict], meta: Optional[dict] = None) -> None:
    payload = {"session_id": session_id, "messages": messages, "meta": meta or {}}
    path = session_path(session_id)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def history_to_langchain_messages(messages: List[dict]) -> List:
    lc_msgs = []
    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        if role == "user":
            lc_msgs.append(HumanMessage(content=content))
        elif role == "assistant":
            lc_msgs.append(AIMessage(content=content))
    return lc_msgs


def print_chat_history(messages: List[dict]) -> None:
    print("history:")
    for i, m in enumerate(messages, start=1):
        role = m.get("role")
        content = m.get("content", "")
        print(f"  {i}. {role}: {content}")
    print("")


def format_context(docs: List, max_chars: int = 1200) -> Tuple[str, int]:
    joined = []
    for d in docs:
        pc = d.page_content.strip()
        src = d.metadata.get("source") or d.metadata.get("path") or "unknown"
        joined.append(f"[source: {src}]\n{pc}")
    all_text = "\n\n---\n\n".join(joined)
    total_len = len(all_text)
    if total_len > max_chars:
        return all_text[:max_chars] + "\n... [truncated]", total_len
    return all_text, total_len


def interactive_session(collection: str, k: int, session_id: str) -> None:
    print(
        "Starting RAG chat session. Type '/exit' to quit, '/clear' to reset, '/history' to view."
    )

    try:
        vs = build_vectorstore(collection)
    except Exception as e:
        print(f"Failed to initialize vector store: {e}")
        sys.exit(1)

    # Load persisted session
    persisted = load_session(session_id)
    if persisted:
        print(f"Resumed session '{session_id}' with {len(persisted)} messages.")
    memory = ConversationSummaryMemory(
        llm=AzureChatOpenAI(model="gpt-5"),
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )
    for m in history_to_langchain_messages(persisted):
        memory.chat_memory.add_message(m)

    try:
        chain = build_chain(vs, k=k, memory=memory)
    except Exception as e:
        print(f"Failed to initialize chat chain: {e}")
        sys.exit(1)

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"/exit", "exit", "quit", "/quit"}:
            print("Goodbye!")
            break
        if cmd in {"/clear", "clear"}:
            memory = ConversationSummaryMemory(
                llm=AzureChatOpenAI(model="gpt-5"),
                memory_key="chat_history",
                return_messages=True,
                output_key="answer",
            )
            chain = build_chain(vs, k=k, memory=memory)
            save_session(session_id, [], meta={"collection": collection, "k": k})
            persisted = []
            print("Context cleared (in-memory and persisted).")
            continue
        if cmd in {"/history", "history"}:
            print_chat_history(persisted)
            continue

        try:
            result = chain.invoke({"question": user_input})
        except Exception as e:
            print(f"Error: {e}")
            continue

        answer = result.get("answer") or result.get("result") or ""
        source_docs = result.get("source_documents", [])
        sources = format_sources(source_docs)

        print(f"assistant> {answer}\n")

        # Persist history (user + assistant turn)
        now = datetime.utcnow().isoformat() + "Z"
        persisted.append({"role": "user", "content": user_input, "timestamp": now})
        persisted.append(
            {
                "role": "assistant",
                "content": answer,
                "timestamp": now,
                "sources": sources.split(", ") if sources else [],
            }
        )
        save_session(session_id, persisted, meta={"collection": collection, "k": k})

        # Print full chat history after update
        print_chat_history(persisted)


def main():
    # Allow optional args: collection name, k, env file
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Interactive RAG session over your Qdrant collection. "
            "Keeps chat history within this process."
        )
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help=f"Qdrant collection name (default: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=3,
        help="Number of chunks to retrieve per turn (default: 3)",
    )
    parser.add_argument(
        "--env",
        dest="env_file",
        default=None,
        help="Path to .env file to load (defaults to .env_chat if present)",
    )
    parser.add_argument(
        "--session",
        dest="session_id",
        default="default",
        help="Session identifier to persist and resume (default: 'default')",
    )

    args = parser.parse_args()

    load_env(args.env_file)
    interactive_session(collection=args.collection, k=args.k, session_id=args.session_id)


if __name__ == "__main__":
    main()
