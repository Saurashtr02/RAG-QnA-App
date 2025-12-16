import streamlit as st
import requests

# Configuration
API_BASE = "http://localhost:8000"

st.set_page_config(page_title="RAG QnA Bot", page_icon="📄")

# Session State Initialization
if "uploaded" not in st.session_state:
    st.session_state.uploaded = False
if "qa_pairs" not in st.session_state:
    st.session_state.qa_pairs = []
if "last_uploaded" not in st.session_state:
    st.session_state.last_uploaded = ""
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None

# Sidebar
st.sidebar.title("⚙️ Settings")
if st.sidebar.button("🔄 Reset Upload"):
    st.session_state.uploaded = False
    st.session_state.qa_pairs = []
    st.session_state.last_uploaded = ""
    st.session_state.last_answer = None
    st.sidebar.success("Upload reset.")

# Main Interface
st.title("📄 RAG-based Q&A Bot")

# Upload Section
st.header("1️⃣ Upload Document")
uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])

if uploaded_file and uploaded_file.name != st.session_state.last_uploaded:
    with st.spinner("Processing..."):
        try:
            files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
            response = requests.post(f"{API_BASE}/upload", files=files)
            
            if response.ok:
                msg = response.json().get("message", "Uploaded successfully.")
                st.success(f"✅ {msg}")
                st.session_state.uploaded = True
                st.session_state.last_uploaded = uploaded_file.name
                st.session_state.qa_pairs = []
                st.session_state.last_answer = None
            else:
                st.error(f"❌ Upload failed: {response.text}")
        except Exception as e:
            st.error(f"❌ Connection error: {e}")

# Q&A Section
st.header("2️⃣ Ask Questions")
question = st.text_input("Your question:")

if st.button("Ask") and question.strip():
    with st.spinner("Thinking..."):
        try:
            response = requests.post(f"{API_BASE}/ask", data={"question": question})
            
            if response.ok:
                data = response.json()
                answer = data.get("answer", "No answer.")
                context = data.get("context", "")
                
                st.markdown(answer)
                st.session_state.qa_pairs.append((question, answer, context))
            else:
                st.error(f"❌ Error: {response.text}")
        except Exception as e:
            st.error(f"❌ Connection error: {e}")

# History
if st.session_state.qa_pairs:
    st.markdown("---")
    st.header("📚 History")
    for idx, (q, a, ctx) in enumerate(reversed(st.session_state.qa_pairs), 1):
        with st.expander(f"Q: {q}"):
            st.markdown(f"**A:** {a}")
            if ctx:
                st.markdown("**Context:**")
                st.text_area("Context", ctx, height=150, key=f"ctx_{idx}")
