import streamlit as st
import asyncio
import json
import time
from langgraph_backend import (
    chatbot,
    evaluate_knowledge_base,
    get_mcp_server_status,
    get_observability_events,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
)
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid


TOOL_LABELS = {
    "calculate": "MCP Math",
    "get_stock_price": "MCP Stock Price",
    "get_weather": "MCP Weather",
    "web_search": "Web Search",
    "fetch_web_page": "Web Page Reader",
    "search_jobs": "Job Search",
    "draft_email": "Email Draft",
    "search_knowledge_base": "Knowledge Base",
    "knowledge_base_agent": "Knowledge Base Agent",
    "news_agent": "News Agent",
    "career_agent": "Career Agent",
}


MCP_SERVER_LABELS = {
    "math": "Math",
    "weather": "Weather",
    "finance": "Finance",
    "web_research": "Web Research",
    "career_data": "Career Data",
    "spotify": "Spotify",
}


def messages_to_history(messages):
    """Convert LangGraph messages into UI history while retaining used tools."""
    history = []
    pending_tools = []

    for message in messages:
        if isinstance(message, HumanMessage):
            history.append({"role": "user", "content": message.content})
        elif isinstance(message, ToolMessage):
            tool_name = getattr(message, "name", "tool")
            tool_label = TOOL_LABELS.get(tool_name, tool_name)
            if tool_label not in pending_tools:
                pending_tools.append(tool_label)
        elif isinstance(message, AIMessage) and message.content:
            history.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "used_tools": pending_tools,
                }
            )
            pending_tools = []

    return history


# =========================== Utilities ===========================
def generate_thread_id():
    return uuid.uuid4()

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

async def load_conversation(thread_id):
    state = await chatbot.aget_state(config={"configurable": {"thread_id": thread_id}})
    return messages_to_history(state.values.get("messages", []))

# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = asyncio.run(retrieve_all_threads())

if "ingested_documents" not in st.session_state:
    st.session_state["ingested_documents"] = {}

add_thread(st.session_state["thread_id"])
thread_key = str(st.session_state["thread_id"])
thread_documents = st.session_state["ingested_documents"].setdefault(thread_key, {})

# ============================ Sidebar ============================
st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")
for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state["thread_id"] = thread_id
        st.session_state["message_history"] = asyncio.run(load_conversation(thread_id))

with st.sidebar.expander("MCP Server Status"):
    for server_name, status in get_mcp_server_status().items():
        label = MCP_SERVER_LABELS.get(server_name, server_name)
        if status["status"] == "available":
            tool_names = ", ".join(status["tools"])
            st.success(f"{label}: available ({tool_names})")
        elif status["status"] == "not_configured":
            st.info(f"{label}: add OAuth credentials to .env")
        else:
            st.error(f"{label}: temporarily unavailable")

st.sidebar.header("Knowledge Base")
if thread_documents:
    document = list(thread_documents.values())[-1]
    st.sidebar.success(
        f"Using {document['filename']} "
        f"({document['chunks']} chunks, {document['documents']} pages)"
    )
else:
    st.sidebar.info("Upload a PDF to enable document questions.")

uploaded_pdf = st.sidebar.file_uploader(
    "Upload PDF", type=["pdf"], key=f"pdf-upload-{thread_key}"
)
if uploaded_pdf and uploaded_pdf.name not in thread_documents:
    with st.sidebar.status("Indexing PDF…", expanded=True) as status_box:
        try:
            summary = asyncio.run(
                ingest_pdf(
                    uploaded_pdf.getvalue(),
                    thread_id=thread_key,
                    filename=uploaded_pdf.name,
                )
            )
            thread_documents[uploaded_pdf.name] = summary
            status_box.update(label="✅ PDF indexed", state="complete", expanded=False)
        except Exception as error:
            status_box.update(label="❌ PDF indexing failed", state="error")
            st.sidebar.error(str(error))

st.sidebar.header("RAG Evaluation")
with st.sidebar.expander("Evaluate this PDF"):
    st.caption("Add manually verified golden cases. Page numbers are the PDF's visible page numbers.")
    eval_cases_json = st.text_area(
        "Golden cases (JSON)",
        placeholder=(
            '[\n'
            '  {"name": "refund window", "question": "What is the refund window?", '
            '"expected_answer": "Customers can request a refund within seven days.", '
            '"expected_pages": [3], "required_terms": ["seven days"]}\n'
            ']'
        ),
        height=180,
        key=f"rag-eval-{thread_key}",
    )
    use_deepeval = st.checkbox(
        "Run DeepEval generator, retriever, and G-Eval judges (uses API calls)",
        key=f"deepeval-enabled-{thread_key}",
    )
    deepeval_threshold = st.slider(
        "DeepEval pass threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        disabled=not use_deepeval,
        key=f"deepeval-threshold-{thread_key}",
    )
    deepeval_judge_model = st.text_input(
        "DeepEval judge model (optional)",
        placeholder="Use DeepEval default when empty",
        disabled=not use_deepeval,
        key=f"deepeval-model-{thread_key}",
    )
    deepeval_safety_threshold = st.slider(
        "Safety pass threshold (toxicity and PII)",
        min_value=0.8,
        max_value=1.0,
        value=0.95,
        step=0.05,
        disabled=not use_deepeval,
        key=f"deepeval-safety-threshold-{thread_key}",
    )
    deepeval_scope_threshold = st.slider(
        "Scope-adherence pass threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        disabled=not use_deepeval,
        key=f"deepeval-scope-threshold-{thread_key}",
    )
    if st.button("Run RAG evaluation", disabled=not thread_documents):
        try:
            raw_cases = json.loads(eval_cases_json)
            if not isinstance(raw_cases, list) or not raw_cases:
                raise ValueError("Golden cases must be a non-empty JSON list.")
            with st.spinner("Running retrieval and grounded-answer checks…"):
                evaluation = asyncio.run(
                    evaluate_knowledge_base(
                        thread_key,
                        raw_cases,
                        use_deepeval=use_deepeval,
                        deepeval_threshold=deepeval_threshold,
                        deepeval_safety_threshold=deepeval_safety_threshold,
                        deepeval_scope_threshold=deepeval_scope_threshold,
                        deepeval_judge_model=deepeval_judge_model.strip() or None,
                    )
                )
            st.success(
                f"{evaluation['passed_cases']}/{evaluation['total_cases']} golden cases passed"
            )
            for result in evaluation["results"]:
                icon = "✅" if result["passed"] else "❌"
                with st.expander(f"{icon} {result['name']}"):
                    st.json(result)
            st.caption(evaluation["note"])
        except (json.JSONDecodeError, ValueError) as error:
            st.error(f"Invalid evaluation case: {error}")
        except Exception as error:
            st.error(f"Evaluation failed: {error}")

# ============================ Main UI ============================

# Render history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("used_tools"):
            used_tools = " → ".join(message["used_tools"])
            st.caption(f"✅ Used: {used_tools}")
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    # Show user's message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    # Assistant streaming block
    with st.chat_message("assistant"):
        turn_started_at = time.time()
        # Use a mutable holder so the generator can set/modify it
        status_holder = {"box": None, "used_tools": []}

        async def ai_only_stream():
            async for message_chunk, metadata in chatbot.astream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                # Lazily create & update the SAME status container when any tool runs
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    tool_label = TOOL_LABELS.get(tool_name, tool_name)
                    if tool_label not in status_holder["used_tools"]:
                        status_holder["used_tools"].append(tool_label)
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using {tool_label} …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using {tool_label} …",
                            state="running",
                            expanded=True,
                        )

                # Stream ONLY assistant tokens
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        # Finalize only if a tool was actually used
        if status_holder["box"] is not None:
            used_tools = " → ".join(status_holder["used_tools"])
            status_holder["box"].update(
                label=f"✅ Used: {used_tools}", state="complete", expanded=False
            )

        agent_events = get_observability_events(
            thread_key, since_epoch=turn_started_at
        )
        if agent_events:
            with st.expander("Agent run details"):
                for event in agent_events:
                    tools_used = " → ".join(event.get("tools", []))
                    duration = event.get("duration_ms")
                    details = []
                    if duration is not None:
                        details.append(f"{duration} ms")
                    if tools_used:
                        details.append(f"tools: {tools_used}")
                    detail_text = f" ({', '.join(details)})" if details else ""
                    icon = {
                        "started": "⏳",
                        "completed": "✅",
                        "failed": "❌",
                        "timed_out": "⏱️",
                    }.get(event["event"], "⚠️")
                    st.caption(
                        f"{icon} {TOOL_LABELS.get(event['agent'], event['agent'])}: "
                        f"{event['event']}{detail_text}"
                    )

    # Save assistant message
    st.session_state["message_history"].append(
        {
            "role": "assistant",
            "content": ai_message,
            "used_tools": status_holder["used_tools"],
        }
    )

    document = thread_document_metadata(thread_key)
    if document:
        st.caption(
            f"Knowledge base: {document['filename']} "
            f"({document['chunks']} chunks, {document['documents']} pages)"
        )
