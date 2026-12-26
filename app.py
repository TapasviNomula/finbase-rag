import os

import streamlit as st
from dotenv import load_dotenv

from rag.ingest import load_chunks
from rag.pipeline import ask
from rag.retriever import Retriever

load_dotenv()
st.set_page_config(page_title="FinBase Support", page_icon="💬")


@st.cache_resource(show_spinner="Indexing the knowledge base...")
def get_retriever():
    return Retriever(load_chunks())


STYLE = """
<style>
.stApp {background:#f5f7fb; color:#14213d;}
header[data-testid="stHeader"] {background:transparent;}
[data-testid="stBottom"] > div {background:#f5f7fb;}
.block-container {max-width:860px; padding-top:2.5rem;}
[data-testid="stSidebar"] {background:#0f1f3d;}
[data-testid="stSidebar"] * {color:#e8eefc;}
[data-testid="stSidebar"] button {background:#1b2f57; border:1px solid #2e4677;}
[data-testid="stSidebar"] button:hover {border-color:#5eead4;}
.hero {background:linear-gradient(120deg,#0f1f3d,#1d4ed8 60%,#0d9488);
       border-radius:18px; padding:28px 32px; margin-bottom:20px;}
.hero h1 {color:#fff; font-size:2rem; margin:0; padding:0;}
.hero p {color:#dbeafe; margin:8px 0 0;}
.st-key-topics button {background:#fff; color:#14213d; border:1px solid #dbe3f0;
       border-radius:14px; min-height:136px; box-shadow:0 2px 8px rgba(15,31,61,.06);}
.st-key-topics button:hover {border-color:#1d4ed8; box-shadow:0 6px 18px rgba(29,78,216,.15);}
.st-key-topics button * {white-space:normal !important; overflow:visible !important; text-overflow:clip !important;}
.st-key-topics button strong {display:block; margin-bottom:6px;}
[data-testid="stChatMessage"] {background:#fff; border:1px solid #e3e9f4; border-radius:14px;}
[data-testid="stExpander"] {background:#f8fafc; border-radius:10px;}
</style>
"""

TOPICS = [
    ("🏦 **Fixed Deposits**", "What is the minimum FD deposit?"),
    ("📲 **UPI & Refunds**", "When will a failed UPI payment be reversed?"),
    ("💳 **Credit Cards**", "What is the annual fee of the Luxe credit card?"),
    ("💰 **Savings Account**", "What is the savings account interest rate?"),
    ("📄 **Personal Loans**", "What are the personal loan foreclosure charges?"),
    ("🛡️ **KYC & Security**", "What do I need for Video KYC?"),
]


def show_sources(sources):
    for number, chunk in sources:
        with st.expander(f"📄 [{number}] {chunk.category}: {chunk.section} "
                         f"({chunk.source}, page {chunk.page})"):
            st.text(chunk.text)


st.markdown(STYLE, unsafe_allow_html=True)
st.markdown('''<div class="hero"><h1>💬 FinBase Support Assistant</h1>
<p>Instant answers from official FinBase policy documents, with sources.</p></div>''',
            unsafe_allow_html=True)

if not os.getenv("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is not set. Add it to .env or the Streamlit secrets.")
    st.stop()

retriever = get_retriever()
history = st.session_state.setdefault("history", [])

clicked = None
with st.sidebar:
    st.title("FinBase")
    st.write("Every answer is checked against six policy documents and shows where "
             "it came from.")
    st.write("If the documents don't cover a question, the assistant says so.")
    if st.button("➕ New chat", use_container_width=True):
        history.clear()

welcome = st.empty()
if not history:
    with welcome.container(key="topics"):
        st.subheader("What can we help you with?")
        columns = st.columns(3)
        for i, (label, sample) in enumerate(TOPICS):
            if columns[i % 3].button(f"{label}\n\n{sample}", use_container_width=True):
                clicked = sample

for message in history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"].replace("$", "\\$"))
        show_sources(message.get("sources", []))

question = st.chat_input("Ask a financial question") or clicked
if question:
    welcome.empty()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents..."):
                result = ask(retriever, question, history)
        except Exception as error:
            print(f"ask() failed: {error!r}")
            st.error("The assistant is unavailable right now. Please try again in a minute.")
            st.stop()
        st.markdown(result["answer"].replace("$", "\\$"))
        show_sources(result["sources"])
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": result["answer"],
                    "sources": result["sources"]})
