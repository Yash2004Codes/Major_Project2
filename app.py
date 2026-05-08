import streamlit as st
import requests
import os

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="OS Tutor", page_icon="🎓", layout="wide")

# Custom CSS to hide Streamlit branding and adjust chat width to look like ChatGPT
st.markdown("""
<style>
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Hide the Streamlit 'running' overlay for a smoother experience */
    div[data-testid="stAppViewContainer"] > div:first-child {
        display: none;
    }
    
    /* Center the chat container like ChatGPT */
    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Make the chat input box look premium */
    .stChatInput {
        padding-bottom: 20px;
    }
    
    /* Style the source expanders */
    .streamlit-expanderHeader {
        font-size: 0.9rem;
        color: #8e8ea0 !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("🎓 OS Tutor AI")
st.markdown("<p style='color: #8e8ea0; font-size: 1.1rem; margin-bottom: 2rem;'>Your intelligent teaching assistant for Operating Systems. Answers strictly grounded in your course materials.</p>", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I am your OS Tutor. What concept would you like to explore today?"}]

# Sidebar
with st.sidebar:
    st.markdown("### 🎓 About OS Tutor")
    st.markdown("This AI assistant is specifically trained on the **Galvin Operating System Concepts** textbook.")
    st.markdown("It will strictly answer questions based on the course material and will refuse to provide 'internet answers' or hallucinated concepts.")
    
    st.markdown("---")
    st.markdown("### 💡 Example Questions")
    st.markdown("- *What is the difference between a mutex and a semaphore?*")
    st.markdown("- *Explain Belady's Anomaly.*")
    st.markdown("- *How does the Translation Lookaside Buffer (TLB) work?*")
    
    st.markdown("---")
    try:
        status_res = requests.get(f"{API_URL}/status")
        if status_res.status_code == 200:
            data = status_res.json()
            docs = data.get("documents", [])
            if docs:
                st.success(f"✅ **Knowledge Base Online**\\n({len(docs)} documents loaded)")
            else:
                st.warning("⚠️ Knowledge base is currently empty. The backend needs to ingest the Galvin textbook.")
        else:
            st.error("❌ Backend offline.")
    except Exception:
        st.error(f"❌ Cannot connect to API at {API_URL}")

# Chat interface
for message in st.session_state.messages:
    avatar = "🧑‍💻" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("View Source References"):
                for src in message["sources"]:
                    st.markdown(f"<span style='color:#10a37f; font-size: 0.9em;'>{src}</span>", unsafe_allow_html=True)

if prompt := st.chat_input("Message OS Tutor..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    # Generate assistant response
    with st.chat_message("assistant", avatar="🤖"):
        message_placeholder = st.empty()
        message_placeholder.markdown("*(Thinking...)*")
        
        try:
            # Added timeout to prevent infinite hanging
            res = requests.post(f"{API_URL}/ask", json={"question": prompt}, timeout=120)
            
            if res.status_code == 200:
                data = res.json()
                answer = data["answer"]
                sources = data.get("sources", [])
                
                # Simulate ChatGPT-like streaming effect
                import time
                full_response = ""
                # Clear the thinking message
                message_placeholder.empty()
                
                # Typewriter effect
                for chunk in answer.split(" "):
                    full_response += chunk + " "
                    message_placeholder.markdown(full_response + "▌")
                    time.sleep(0.03) # Adjust speed here
                
                message_placeholder.markdown(full_response)
                
                if sources and not any("no source references" in s for s in sources):
                    with st.expander("View Source References"):
                        for src in sources:
                            st.markdown(f"<span style='color:#10a37f; font-size: 0.9em;'>{src}</span>", unsafe_allow_html=True)
                            
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer,
                    "sources": sources if not any("no source references" in s for s in sources) else []
                })
            else:
                err = res.json().get('detail', 'Error communicating with API')
                message_placeholder.error(f"⚠️ {err}")
        except requests.exceptions.ConnectionError:
            message_placeholder.error("❌ Could not connect to backend. Please ensure the FastAPI server is running.")
        except requests.exceptions.Timeout:
            message_placeholder.error("⏳ The backend took too long to respond. Please try again.")
