import streamlit as st
import os
from rag_engine import SanskritRAGEngine

# Cache the engine to avoid reloading model on every Streamlit rerun
@st.cache_resource
def load_engine():
    return SanskritRAGEngine()

# Set Page Config
st.set_page_config(page_title="Sanskrit RAG System", page_icon="📜", layout="wide")

# Custom CSS for aesthetics
st.markdown("""
<style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
    }
    .source-box {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.title("📜 Sanskrit Document Retrieval-Augmented Generation")
st.markdown("---")

# Sidebar for Setup & Info
with st.sidebar:
    st.header("⚙️ Configuration")
    db_path = os.path.join(os.path.dirname(__file__), "..", "db_v2")
    # Check for common model locations (direct model file or huggingface cache)
    model_direct = os.path.join(os.path.dirname(__file__), "..", "models", "mistral-7b-instruct-v0.1.Q4_K_S.gguf")
    model_cache = os.path.join(os.path.dirname(__file__), "..", "models", ".cache", "huggingface", "mistral-7b-instruct-v0.1.Q4_K_S.gguf")
    model_path = None
    model_name = None
    if os.path.exists(model_direct):
        model_path = model_direct
        model_name = "Mistral-7B"
    elif os.path.exists(model_cache):
        model_path = model_cache
        model_name = "Mistral-7B"

    if os.path.exists(db_path):
        st.success("✅ Vector Database Found")
    else:
        st.error("❌ Database not found. Run `ingest.py` first.")

    if model_path and os.path.exists(model_path):
        st.success(f"✅ LLM Model Found: {model_name}")
    else:
        st.error("❌ Model not found. Run `download_model.py` first.")

    st.info("System: CPU Only Inference")

# Main Query Section
st.subheader("🔍 Ask a question from Sanskrit Documents")
user_query = st.text_input("Enter your query (Sanskrit or Romanized):", placeholder="Example: Who is Arjun in Bhagavad Gita?")

if st.button("Generate Answer"):
    if not user_query:
        st.warning("Please enter a query.")
    elif not os.path.exists(db_path) or not model_path or not os.path.exists(model_path):
        st.error("Prerequisites missing. Check sidebar.")
    else:
        with st.spinner("🧠 Thinking... This may take a moment on CPU..."):
            try:
                # Load cached engine (prevents model reloading)
                engine = load_engine()
                
                answer, sources = engine.query(user_query)
                
                # Display Result
                st.success("### Answer:")
                st.write(answer)
                
                # Display Sources
                with st.expander("📚 View Source Context"):
                    for i, doc in enumerate(sources):
                        st.markdown(f"**Source {i+1}:** {doc.metadata.get('source', 'Unknown')}")
                        st.markdown(f"<div class='source-box'>{doc.page_content}</div>", unsafe_allow_html=True)
                        st.markdown("---")
            except Exception as e:
                st.error(f"An error occurred: {e}")

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center;'>Built for Sanskrit Document Analysis - Assignment</p>", unsafe_allow_html=True)
