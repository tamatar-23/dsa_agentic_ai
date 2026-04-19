"""
capstone_streamlit.py - DSA Study Agent
Run: streamlit run capstone_streamlit.py
"""

import uuid

import streamlit as st

from agent import DOMAIN_DESCRIPTION, DOMAIN_NAME, KB_TOPICS, build_agent_components


st.set_page_config(page_title=DOMAIN_NAME, page_icon="", layout="centered")
st.title(f" {DOMAIN_NAME}")
st.caption(DOMAIN_DESCRIPTION)


@st.cache_resource
def load_agent():
    return build_agent_components()


try:
    agent_app, _embedder, collection, _llm = load_agent()
    st.success(f"Knowledge base loaded: {collection.count()} documents")
except Exception as exc:
    st.error(f"Failed to load agent: {exc}")
    st.stop()


if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())[:8]


with st.sidebar:
    st.header("About")
    st.write(DOMAIN_DESCRIPTION)
    st.write(f"Session: {st.session_state.thread_id}")
    st.divider()
    st.write("Topics covered:")
    for topic in KB_TOPICS:
        st.write(f"- {topic}")
    if st.button("New conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.rerun()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


if prompt := st.chat_input("Ask your DSA question..."):
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = agent_app.invoke(
                {"question": prompt},
                config={"configurable": {"thread_id": st.session_state.thread_id}},
            )
            answer = result.get(
                "answer", "Sorry, I could not generate an answer."
            )
        st.write(answer)
        st.caption(
            f"Faithfulness: {result.get('faithfulness', 0.0):.2f} | "
            f"Sources: {result.get('sources', [])}"
        )

    st.session_state.messages.append({"role": "assistant", "content": answer})
