
import hashlib
import os
import uuid
from pathlib import Path

import streamlit as st

from src.config import settings
from src.ingestion import load_documents, split_documents
from src.rag import RAG
from src.vector_store import VectorStore


LOGO_PATH = Path(__file__).parent / "assets" / "Logo_vssut.svg.webp"

COLLEGE_WEBSITE = "https://www.vssut.ac.in/"
LOCATION_URL = "https://maps.app.goo.gl/fw5UUFKs6oempwL68"
MAP_EMBED_URL = "https://www.google.com/maps?q=21.4974486,83.9039969&z=16&output=embed"

st.set_page_config(
    page_title="VSSUT Buddy",
    page_icon=str(LOGO_PATH),
    layout="wide",
)

st.markdown(
    """
    <style>
    .stMainBlockContainer {
        max-width: 900px !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_key() -> str | None:
    if settings.google_api_key:
        return settings.google_api_key
    try:
        return st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        return os.getenv("GOOGLE_API_KEY")


def get_dataset_signature() -> str:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()

    for path in sorted(settings.data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".md", ".php"}:
            if path.suffix.lower() == ".md" and path.with_suffix(".php").is_file():
                continue

            stat = path.stat()
            relative_path = path.relative_to(settings.data_dir).as_posix()
            digest.update(
                f"{relative_path}:{stat.st_size}:{stat.st_mtime_ns}".encode()
            )

    return digest.hexdigest()


@st.cache_resource(max_entries=1, show_spinner="Preparing the document knowledge base...")
def prepare_knowledge_base(dataset_signature: str) -> tuple[VectorStore, int, int]:
    store = VectorStore(
        settings.chroma_dir,
        settings.collection_name,
        settings.embedding_model,
    )

    store.clear()
    documents = load_documents(settings.data_dir)

    if not documents:
        return store, 0, 0

    chunks = split_documents(
        documents,
        settings.chunk_size,
        settings.chunk_overlap,
    )

    store.add_documents(chunks)

    return store, len(documents), len(chunks)


@st.cache_resource(show_spinner=False)
def get_rag(dataset_signature: str, api_key: str) -> RAG:
    store, _, _ = prepare_knowledge_base(dataset_signature)
    return RAG(store, api_key, settings.gemini_model)


if LOGO_PATH.is_file():
    logo_col, title_col = st.columns([1, 12], vertical_alignment="center")

    with logo_col:
        st.image(str(LOGO_PATH), width=72)

    with title_col:
        st.title("VSSUT Buddy")
else:
    st.title("VSSUT Buddy")

st.caption("Your friendly guide to Veer Surendra Sai University of Technology, Burla.")

dataset_signature = get_dataset_signature()

try:
    vector_store, document_count, chunk_count = prepare_knowledge_base(
        dataset_signature
    )
except Exception as exc:
    st.error(f"Could not prepare the document knowledge base: {exc}")
    st.stop()

api_key = get_api_key()

if not document_count or not chunk_count:
    st.info(
        "The knowledge base is empty. The project owner needs to add PDF, TXT, "
        "Markdown, or PHP files to `data/` and redeploy."
    )


if "chats" not in st.session_state:
    old_messages = st.session_state.pop("messages", [])
    st.session_state.chats = {}
    st.session_state.chat_order = []
    st.session_state.active_chat_id = None

    if old_messages:
        legacy_id = uuid.uuid4().hex

        first_query = next(
            (
                message["content"]
                for message in old_messages
                if message["role"] == "user"
            ),
            "Previous chat",
        )

        st.session_state.chats[legacy_id] = {
            "title": first_query[:40].rstrip()
            + ("..." if len(first_query) > 40 else ""),
            "messages": old_messages,
        }

        st.session_state.chat_order.append(legacy_id)
        st.session_state.active_chat_id = legacy_id


def create_chat() -> str:
    chat_id = uuid.uuid4().hex

    st.session_state.chats[chat_id] = {
        "title": "New chat",
        "messages": [],
    }

    st.session_state.chat_order.insert(0, chat_id)
    st.session_state.active_chat_id = chat_id

    return chat_id


with st.sidebar:
    st.markdown(
        f"<h2 style='margin-bottom: 5px;'><a href='{COLLEGE_WEBSITE}' "
        "target='_blank' style='text-decoration: none; color: inherit;'>"
        "Veer Surendra Sai University of Technology, Burla ↗</a></h2>",
        unsafe_allow_html=True,
    )

    # st.markdown(
    #     "Veer Surendra Sai University of Technology, Burla"
    # )


    st.components.v1.iframe(
        MAP_EMBED_URL,
        height=170,
        scrolling=True,
    )

    # st.divider()

    st.button(
        "＋ New chat",
        key="new_chat",
        on_click=create_chat,
        use_container_width=True,
        type="primary",
    )

    # st.divider()
    st.header("Recent Chats")

    if st.session_state.chat_order:
        # st.caption("Recent chats")

        for chat_id in st.session_state.chat_order:
            chat = st.session_state.chats[chat_id]

            first_query = next(
                (
                    message["content"]
                    for message in chat["messages"]
                    if message["role"] == "user"
                ),
                "No messages yet",
            )

            if chat["title"] == "New chat" and chat["messages"]:
                chat["title"] = first_query[:40].rstrip()

                if len(first_query) > 40:
                    chat["title"] += "..."

            if st.button(
                chat["title"],
                key=f"open_chat_{chat_id}",
                use_container_width=True,
                type="secondary",
            ):
                st.session_state.active_chat_id = chat_id


active_chat_id = st.session_state.active_chat_id

active_chat = (
    st.session_state.chats.get(active_chat_id)
    if active_chat_id
    else None
)

messages = active_chat["messages"] if active_chat else []

for message in messages:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])


chat_enabled = bool(document_count and chunk_count and api_key)

question = st.chat_input(
    "Ask a question...",
    disabled=not chat_enabled,
)

if question:
    if not active_chat:
        active_chat_id = create_chat()
        active_chat = st.session_state.chats[active_chat_id]

    history = active_chat["messages"][-12:]

    if active_chat["title"] == "New chat":
        active_chat["title"] = question[:40].rstrip()

        if len(question) > 40:
            active_chat["title"] += "..."

    active_chat["messages"].append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner(
                "Retrieving passages and generating an answer..."
            ):
                rag = get_rag(dataset_signature, api_key)

                answer, _ = rag.ask(
                    question,
                    settings.top_k,
                    history=history,
                )

            st.markdown(answer)

            active_chat["messages"].append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )

        except Exception as exc:
            active_chat["messages"].append(
                {
                    "role": "assistant",
                    "content": f"The question could not be answered: {exc}",
                    "error": True,
                }
            )

        st.rerun()
