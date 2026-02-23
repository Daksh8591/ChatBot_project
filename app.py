import streamlit as st
import time
import os
import json
from datetime import datetime

# --- SET YOUR HUGGING FACE TOKEN HERE ---
# os.environ["HF_TOKEN"] = "your_huggingface_token_here"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma  
from langchain_community.llms import Ollama
from langchain_classic.chains import RetrievalQA

# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="IPC Legal Genius",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. MULTI-CHAT STORAGE SYSTEM ---
CHAT_FILE = "all_chats_history.json"

def load_all_chats():
    """Loads all chat sessions from the JSON file."""
    if os.path.exists(CHAT_FILE):
        with open(CHAT_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}
    return {}

def save_all_chats(chats_dict):
    """Saves all chat sessions to the JSON file."""
    with open(CHAT_FILE, "w") as f:
        json.dump(chats_dict, f, indent=4)

# --- 3. THEME & CSS ---
def apply_custom_styling():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .stApp { background-color: #0E1117; }
        section[data-testid="stSidebar"] { background-color: #161B22; border-right: 1px solid #30363D; }
        .block-container { padding-top: 2rem; }
        .stChatMessage { background-color: transparent; border: none; }
        [data-testid="stChatMessage"]:nth-child(odd) { background-color: transparent;  }
        [data-testid="stChatMessage"]:nth-child(even) { background-color: #161B22; border-radius: 10px; padding: 10px; border: 1px solid #30363D; }
        .stChatMessage .stChatMessageAvatar { background-color: #21262D; color: white; }
        .stChatInputContainer { padding-bottom: 20px; }
        .stChatInputContainer textarea { background-color: #161B22; color: #E6EDF3; border: 1px solid #30363D; border-radius: 12px; }
        .stChatInputContainer textarea:focus { border-color: #58A6FF; box-shadow: 0 0 0 1px #58A6FF; }
        .gradient-text { background: linear-gradient(90deg, #58A6FF 0%, #BC8CFF 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 700; font-size: 2.5rem; text-align: center; margin-bottom: 10px; }
        
        /* New Chat Button */
        div.stButton > button[kind="primary"] { background-color: #238636; color: white; border: none; border-radius: 6px; }
        div.stButton > button[kind="primary"]:hover { background-color: #2ea043; }
        
        /* History Buttons */
        div.stButton > button[kind="secondary"] { background-color: transparent; color: #C9D1D9; border: 1px solid #30363D; text-align: left; padding-left: 10px; }
        div.stButton > button[kind="secondary"]:hover { border-color: #8B949E; }
        </style>
    """, unsafe_allow_html=True)

# --- 4. LOGIC & RAG ---
DB_PATH = "vector_db/"

@st.cache_resource
def load_rag_system():
    if not os.path.exists(DB_PATH):
        return None
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    llm = Ollama(model="llama3", temperature=0.1) 
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    return qa_chain

def stream_text(text):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.04)

# --- 5. INITIALIZE SESSION STATE ---
if "all_chats" not in st.session_state:
    st.session_state.all_chats = load_all_chats()

# If no chats exist, create a default one
if not st.session_state.all_chats:
    st.session_state.all_chats = {"New Chat": []}

# Set the current active chat
if "current_chat_id" not in st.session_state:
    # Load the most recent chat
    st.session_state.current_chat_id = list(st.session_state.all_chats.keys())[-1]

# Set the messages to the currently active chat
st.session_state.messages = st.session_state.all_chats[st.session_state.current_chat_id]

# --- 6. UI LAYOUT ---
apply_custom_styling()

# -- Sidebar: History & Controls --
with st.sidebar:
    st.markdown("### ⚖️ Legal GPT")
    
    # New Chat Button
    if st.button("➕ New Conversation", type="primary", use_container_width=True):
        new_id = f"Chat {datetime.now().strftime('%b %d, %H:%M')}"
        st.session_state.all_chats[new_id] = []
        st.session_state.current_chat_id = new_id
        save_all_chats(st.session_state.all_chats)
        st.rerun()
    
    st.markdown("---")
    st.markdown("#### 📚 Chat History")
    
    # Render a button for every saved chat
    # We use reversed() so the newest chats show at the top
    for chat_id in reversed(list(st.session_state.all_chats.keys())):
        # Highlight the currently active chat with an icon
        btn_label = f"📍 {chat_id}" if chat_id == st.session_state.current_chat_id else f"💬 {chat_id}"
        
        if st.button(btn_label, type="secondary", use_container_width=True, key=chat_id):
            st.session_state.current_chat_id = chat_id
            st.session_state.messages = st.session_state.all_chats[chat_id]
            st.rerun()

    st.markdown("---")
    if st.button("🗑️ Clear All History", use_container_width=True):
        st.session_state.all_chats = {"New Chat": []}
        st.session_state.current_chat_id = "New Chat"
        save_all_chats(st.session_state.all_chats)
        st.rerun()

# -- Main Chat Area --
st.markdown('<div class="gradient-text">IPC CHATBOT</div>', unsafe_allow_html=True)
st.markdown(f'<p style="text-align: center; color: #8B949E; margin-bottom: 30px;">Currently viewing: <b>{st.session_state.current_chat_id}</b></p>', unsafe_allow_html=True)

# Load System
qa_system = load_rag_system()

# Display Current Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="👤" if message["role"] == "user" else "⚖️"):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📚 Legal References"):
                st.markdown(message["sources"])

# -- User Input --
if prompt := st.chat_input("Ask a legal question (e.g., 'What is Section 302?')..."):
    
    # Update UI First
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.all_chats[st.session_state.current_chat_id] = st.session_state.messages
    save_all_chats(st.session_state.all_chats)
    
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Generate Assistant Response
    with st.chat_message("assistant", avatar="⚖️"):
        response_placeholder = st.empty()
        
        if qa_system is None:
            full_response = "⚠️ **Error:** Vector Database not found."
            response_placeholder.markdown(full_response)
            sources_text = ""
        else:
            with st.spinner("Analyzing IPC Sections..."):
                try:
                    result = qa_system.invoke({"query": prompt})
                    full_response = result["result"]
                    
                    source_docs = result.get("source_documents", [])
                    if source_docs:
                        sources_text = "\n".join([f"- **Source:** {doc.metadata.get('source', 'IPC Document')} (Page {doc.metadata.get('page', 'N/A')})" for doc in source_docs])
                    else:
                        sources_text = ""

                    response_placeholder.write_stream(stream_text(full_response))
                    
                    if sources_text:
                        with st.expander("📚 Legal References"):
                            st.markdown(sources_text)

                except Exception as e:
                    full_response = f"An error occurred: {str(e)}"
                    response_placeholder.error(full_response)
                    sources_text = ""

    # Save Assistant Message
    st.session_state.messages.append({
        "role": "assistant", 
        "content": full_response,
        "sources": sources_text
    })
    st.session_state.all_chats[st.session_state.current_chat_id] = st.session_state.messages
    save_all_chats(st.session_state.all_chats)