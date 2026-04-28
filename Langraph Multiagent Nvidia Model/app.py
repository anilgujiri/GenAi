import streamlit as st
from rag_oneshot import summarize_document
from agents import llm
from graph import app

import warnings
warnings.filterwarnings("ignore")
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)


st.title("Multi Agent Chatbot")

uploaded_file = st.file_uploader("Upload document")

if uploaded_file:
    text = uploaded_file.read().decode("utf-8")
    summary = summarize_document(llm, text)
    st.write("Summary")
    st.write(summary)

if "messages" not in st.session_state:
    st.session_state.messages = []

query = st.text_input("Ask something")

if st.button("Run"):

    result = app.invoke({

        "input": query,
        "messages": st.session_state.messages
    })
    print(result['messages'])
    st.session_state.messages = result["messages"]
    st.write(result["result"])