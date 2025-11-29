"""
Streamlit App for LawAI - Indian Law Assistant
Ask questions about Indian law and get AI-powered answers
"""
import streamlit as st
from chat import ask

# Page configuration
st.set_page_config(
    page_title="LawAI - Indian Law Assistant",
    page_icon="⚖️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for premium styling
st.markdown("""
<style>
    /* Main container */
    .main {
        padding: 2rem 1rem;
    }
    
    /* Header styling */
    .header-container {
        text-align: center;
        margin-bottom: 2rem;
        padding: 1.5rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        color: white;
    }
    
    .header-container h1 {
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    
    .header-container p {
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    /* Input styling */
    .stTextArea textarea {
        border-radius: 8px;
        border: 2px solid #e0e0e0;
        font-size: 1rem;
    }
    
    /* Button styling */
    .stButton button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        transition: transform 0.2s;
    }
    
    .stButton button:hover {
        transform: translateY(-2px);
    }
    
    /* Answer box */
    .answer-box {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
        color: #2c3e50 !important;
    }
    
    .answer-box p, .answer-box div, .answer-box span {
        color: #2c3e50 !important;
    }
    
    /* Sources */
    .source-box {
        background: #fff;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        margin: 0.5rem 0;
        color: #2c3e50 !important;
    }
    
    .source-box strong {
        color: #667eea !important;
    }
    
    /* Ensure all markdown content has dark text */
    .stMarkdown {
        color: #2c3e50 !important;
    }
    
    /* Examples */
    .example-button {
        background: #f0f2f6;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        margin: 0.25rem;
        cursor: pointer;
        transition: background 0.2s;
    }
    
    .example-button:hover {
        background: #e0e4eb;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="header-container">
    <h1>⚖️ Indian Law AI Assistant</h1>
    <p>Ask questions regarding Indian law and get answers based on the <strong>Bharatiya Nyaya Sanhita (BNS)</strong></p>
</div>
""", unsafe_allow_html=True)

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "show_sources" not in st.session_state:
    st.session_state.show_sources = False

# Example questions
st.markdown("### 💡 Example Questions")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🔒 Theft Punishment", use_container_width=True):
        st.session_state.current_query = "What is the punishment for theft?"

with col2:
    if st.button("👮 Arrest Rights", use_container_width=True):
        st.session_state.current_query = "Explain the rights of an arrested person."

with col3:
    if st.button("📢 Defamation Laws", use_container_width=True):
        st.session_state.current_query = "What constitutes defamation under the new laws?"

# Main input
st.markdown("### 📝 Your Question")
query = st.text_area(
    "",
    placeholder="e.g., What is the punishment for theft under BNS?",
    height=100,
    key="query_input",
    value=st.session_state.get("current_query", "")
)

# Clear the current_query after displaying
if "current_query" in st.session_state and query:
    del st.session_state.current_query

# Submit button
submit = st.button("🚀 Ask LawAI", type="primary", use_container_width=True)

# Process query
if submit and query.strip():
    with st.spinner("🔍 Searching legal database and generating answer..."):
        try:
            # Call the ask function with return_chunks=True to get sources
            response = ask(query, return_chunks=True)
            
            answer = response["answer"]
            contexts = response["contexts"]
            
            # Display answer
            st.markdown("### 📋 Answer")
            st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)
            
            # Display sources in an expander
            with st.expander("📚 Legal Sources & Context", expanded=False):
                for i, ctx in enumerate(contexts):
                    st.markdown(f"""
                    <div class="source-box">
                        <strong>Source {i+1}:</strong><br>
                        {ctx}
                    </div>
                    """, unsafe_allow_html=True)
            
            # Store in session state
            st.session_state.messages.append({
                "query": query,
                "answer": answer,
                "contexts": contexts
            })
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

elif submit:
    st.warning("⚠️ Please enter a question.")

# Display chat history (optional)
if st.session_state.messages:
    with st.expander("📜 Chat History", expanded=False):
        for i, msg in enumerate(reversed(st.session_state.messages)):
            st.markdown(f"**Q{len(st.session_state.messages) - i}:** {msg['query']}")
            st.markdown(f"**A:** {msg['answer'][:200]}...")
            st.markdown("---")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d; padding: 1rem;">
    <p>⚖️ <strong>LawAI</strong> - Powered by AI | Built with Streamlit</p>
    <p style="font-size: 0.9rem;">Answers are AI-generated. Always consult a legal professional for critical matters.</p>
</div>
""", unsafe_allow_html=True)
