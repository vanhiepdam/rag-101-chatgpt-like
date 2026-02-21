from __future__ import annotations

import os
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from query_session import (
    DEFAULT_COLLECTION,
    load_env,
    build_vectorstore,
    build_chain,
    history_to_langchain_messages,
    load_session,
    save_session,
    format_sources,
    format_context,
    QA_TEMPLATE,
)
from langchain.memory import ConversationSummaryMemory
from langchain.schema import AIMessage, SystemMessage, HumanMessage
from langchain_openai import AzureChatOpenAI
import asyncio
import json as pyjson

try:
    from langchain.callbacks import AsyncIteratorCallbackHandler
except Exception:  # Fallback path for older langchain
    from langchain.callbacks.streaming_aiter import AsyncIteratorCallbackHandler  # type: ignore


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Logical thread identifier")
    question: str
    collection: Optional[str] = DEFAULT_COLLECTION
    k: int = 3
    return_context: bool = True


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    context: Optional[str] = None
    context_length: int = 0
    chat_history: List[dict] = []


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load env on startup; prefer .env_chat if available
    load_env(None)
    yield


app = FastAPI(title="RAG Chat API", version="1.0", lifespan=lifespan)

# CORS (use permissive defaults for local/dev; tighten for prod)
_origins = os.getenv("CORS_ORIGINS", "*")
allow_origins = [o.strip() for o in _origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Cache vectorstores to avoid rebuilding clients/embeddings each request
VECTORSTORES: Dict[str, object] = {}


def get_vectorstore(collection: str):
    if collection not in VECTORSTORES:
        VECTORSTORES[collection] = build_vectorstore(collection)
    return VECTORSTORES[collection]


# Note: startup/shutdown events are deprecated; use lifespan above
@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    return {"session_id": session_id, "messages": load_session(session_id)}


@app.get("/", response_class=HTMLResponse)
def serve_chat_html():
    here = os.path.dirname(__file__)
    path = os.path.join(here, "chat.html")
    if os.path.exists(path):
        return FileResponse(path, media_type="text/html; charset=utf-8")
    # Fallback minimal page if file not found
    return HTMLResponse("""
    <!doctype html><html><head><meta charset='utf-8'><title>RAG Chat</title></head>
    <body><p>chat.html not found. Place it next to api_server.py.</p></body></html>
    """)


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str):
    # Clear persisted state (stateless API keeps no in-memory sessions)
    save_session(session_id, [], meta={})
    return {"ok": True}


def _messages_to_text(messages: List) -> str:
    parts = []
    for m in messages:
        role = "assistant" if isinstance(m, AIMessage) else "user" if isinstance(m, HumanMessage) else "system"
        parts.append(f"{role}: {getattr(m, 'content', '')}")
    return "\n".join(parts)


def _sse(obj: dict) -> bytes:
    return ("data: " + pyjson.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Stream tokens using Server-Sent Events (SSE).

    Strategy (stateless):
    - Rehydrate memory from persisted JSON each call
    - Condense question with history
    - Retrieve context with threshold
    - If no docs: stream general LLM answer
    - If docs: stream context-grounded answer
    - At end: emit context + sources + persist history
    """
    try:
        vs = get_vectorstore(req.collection)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vector store error: {e}")

    # Memory setup (stateless): rebuild from persisted history for this request
    memory = ConversationSummaryMemory(
        llm=AzureChatOpenAI(model="gpt-5"),
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )
    for m in history_to_langchain_messages(load_session(req.session_id)):
        memory.chat_memory.add_message(m)

    # Build condensed question
    llm_condense = AzureChatOpenAI(model="gpt-5")
    # Use a compact summary of history for condense to reduce tokens
    # Note: ConversationSummaryMemory summarizes when saving context; here we compute a one-shot summary.
    try:
        summary_llm = AzureChatOpenAI(model="gpt-5")
        summary_memory = ConversationSummaryMemory(
            llm=summary_llm,
            memory_key="chat_history",
            return_messages=False,
        )
        # Seed with existing messages
        for m in memory.chat_memory.messages:
            summary_memory.chat_memory.add_message(m)
        # Compute one-shot summary of the entire history
        chat_hist_text = summary_memory.load_memory_variables({}).get("chat_history", "")
    except Exception:
        # Fallback to raw transcript if summary fails
        chat_hist_text = _messages_to_text(memory.chat_memory.messages)
    condense_template = (
        "Given the following conversation and a follow up question, rephrase the follow up question to be a "
        "standalone question in the same language.\n\nChat History:\n{chat_history}\n\nFollow Up Input: {question}\nStandalone Question:"
    )
    condense_prompt = condense_template.format(chat_history=chat_hist_text, question=req.question)
    try:
        condensed = await llm_condense.ainvoke(condense_prompt)
        standalone_q = getattr(condensed, "content", str(condensed))
        print(str(condensed))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Condense error: {e}")

    # Retrieve docs
    retriever = vs.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": req.k, "score_threshold": 0.7},
    )
    try:
        docs = retriever.get_relevant_documents(standalone_q)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieve error: {e}")

    async def token_generator():
        answer_buf = []
        used_fallback = False
        sources_list: List[str] = []
        ctx_text = None
        ctx_len = 0

        if not docs:
            # Fallback: stream general knowledge answer based on chat history + new question
            handler = AsyncIteratorCallbackHandler()
            llm = AzureChatOpenAI(model="gpt-5", streaming=True, callbacks=[handler])
            # Build message list from memory and current question
            messages = []
            messages.append(
                SystemMessage(
                    content=(
                        "You are a helpful assistant. Format responses in Markdown. "
                        "When including code, use triple backticks with a language tag (e.g., ```python)."
                    )
                )
            )
            messages.extend(memory.chat_memory.messages)
            messages.append(HumanMessage(content=req.question))
            task = asyncio.create_task(llm.ainvoke(messages))
            used_fallback = True

            yield _sse({"event": "context", "data": {"sources": [], "note": "no retrieved documents"}})

            async for token in handler.aiter():
                answer_buf.append(token)
                yield _sse({"event": "token", "data": token})

            resp = await task
            final_answer = getattr(resp, "content", "".join(answer_buf) or str(resp))
        else:
            # With context: stream answer grounded in retrieved docs
            handler = AsyncIteratorCallbackHandler()
            llm = AzureChatOpenAI(model="gpt-5", streaming=True, callbacks=[handler])
            context_blob, ctx_len = format_context(docs)
            qa_prompt = QA_TEMPLATE.format(context=context_blob, question=standalone_q)

            # Announce context up-front
            sources_list = [d.metadata.get("source") or d.metadata.get("path") or "unknown" for d in docs]
            ctx_payload = {"sources": sources_list, "length": ctx_len}
            if req.return_context:
                ctx_payload["context"] = context_blob
            yield _sse({"event": "context", "data": ctx_payload})

            task = asyncio.create_task(llm.ainvoke(qa_prompt))
            async for token in handler.aiter():
                answer_buf.append(token)
                yield _sse({"event": "token", "data": token})
            resp = await task
            final_answer = getattr(resp, "content", "".join(answer_buf) or str(resp))

        # Persist turn
        persisted = load_session(req.session_id)
        persisted.append({"role": "user", "content": req.question})
        persisted.append({"role": "assistant", "content": final_answer, "sources": sources_list})
        save_session(req.session_id, persisted, meta={"collection": req.collection, "k": req.k})

        yield _sse(
            {
                "event": "final",
                "data": {
                    "answer": final_answer,
                    "sources": sources_list,
                    "context_length": ctx_len,
                },
            }
        )

    headers = {"Cache-Control": "no-cache"}
    return StreamingResponse(token_generator(), media_type="text/event-stream", headers=headers)


@app.get("/chat/stream")
async def chat_stream_get(
    session_id: str,
    question: str,
    collection: Optional[str] = DEFAULT_COLLECTION,
    k: int = 3,
    return_context: bool = True,
):
    """GET variant for streaming to avoid 405s on proxies expecting SSE over GET."""
    req = ChatRequest(
        session_id=session_id,
        question=question,
        collection=collection,
        k=k,
        return_context=return_context,
    )
    return await chat_stream(req)


if __name__ == "__main__":
    # Run with: uvicorn api_server:app --reload
    import uvicorn
    uvicorn.run(
        "api_server:app",
        reload=True
    )
