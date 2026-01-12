import streamlit as st
import requests
import uuid

# FastAPI endpoint
API_URL = "http://127.0.0.1:8000/chat"

st.set_page_config(
    page_title="Hybrid RAG PDF Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Hybrid RAG PDF Chatbot")
st.caption("Streamlit UI • FastAPI Backend • Vector DB + KG")

# Create session_id once per browser session
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# Chat history (UI only)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
user_query = st.chat_input("Ask a question from the PDF...")

if user_query:
    # Show user message
    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )
    with st.chat_message("user"):
        st.markdown(user_query)

    # Call FastAPI backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            payload = {
                "session_id": st.session_state.session_id,
                "question": user_query
            }

            response = requests.post(API_URL, json=payload)

            if response.status_code == 200:
                data = response.json()
                answer = data["answer"]
            else:
                answer = f"❌ Error: {response.text}"

            st.markdown(answer)

    # Save assistant message
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )