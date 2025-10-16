import streamlit as st
import numpy as np
import faiss
import pandas as pd
from gensim.models import FastText
import os
import time

# Page configuration
st.set_page_config(
    page_title="News Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better performance
st.markdown("""
<style>
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
    .result-card {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_fasttext_model():
    """Load FastText model separately"""
    try:
        model = FastText.load("../models/fasttext_model.model")
        return model
    except Exception as e:
        st.error(f"Error loading FastText model: {str(e)}")
        return None

@st.cache_resource(show_spinner=False)
def load_faiss_index():
    """Load FAISS index separately"""
    try:
        idx = faiss.read_index("../artifacts/faiss_index.index")
        return idx
    except Exception as e:
        st.error(f"Error loading FAISS index: {str(e)}")
        return None

@st.cache_data(show_spinner=False)
def load_dataframe():
    """Load dataframe with only necessary columns"""
    try:
        # Load only required columns to save memory
        df = pd.read_csv("../artifacts/processed_corpus.csv")
        return df
    except Exception as e:
        st.error(f"Error loading dataframe: {str(e)}")
        return None

def get_vector(text, model):
    """Convert text into average FastText vector."""
    words = [w for w in text.split() if w in model.wv.key_to_index]
    if not words:
        return np.zeros(model.vector_size)
    return np.mean([model.wv[w] for w in words], axis=0)

def search_similar_news(query, ft_model, index, df, top_k=5):
    """Return top similar news from FAISS index."""
    try:
        query_vec = get_vector(query, ft_model).reshape(1, -1).astype('float32')
        faiss.normalize_L2(query_vec)
        distances, indices = index.search(query_vec, top_k)
        
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(df):  # Boundary check
                results.append({
                    'headline': df.iloc[idx]['headline'],
                    'description': df.iloc[idx]['short_description'] if 'short_description' in df.columns else 'N/A',
                    'score': float(dist),
                    'category': df.iloc[idx].get('category', 'N/A'),
                })
        return results
    except Exception as e:
        st.error(f"Search error: {str(e)}")
        return []

# Initialize session state
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
    st.session_state.ft_model = None
    st.session_state.index = None
    st.session_state.df = None

# Main app
st.title("🔍 News Search Engine")
st.markdown("Search through news articles using semantic similarity")

# Load models only once
if not st.session_state.models_loaded:
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Load FastText model
    status_text.text("⏳ Loading FastText model...")
    progress_bar.progress(33)
    st.session_state.ft_model = load_fasttext_model()
    
    if st.session_state.ft_model is None:
        st.error("❌ Failed to load FastText model")
        st.stop()
    
    # Load FAISS index
    status_text.text("⏳ Loading FAISS index...")
    progress_bar.progress(66)
    st.session_state.index = load_faiss_index()
    
    if st.session_state.index is None:
        st.error("❌ Failed to load FAISS index")
        st.stop()
    
    # Load dataframe
    status_text.text("⏳ Loading news corpus...")
    progress_bar.progress(100)
    st.session_state.df = load_dataframe()
    
    if st.session_state.df is None:
        st.error("❌ Failed to load news corpus")
        st.stop()
    
    st.session_state.models_loaded = True
    progress_bar.empty()
    status_text.empty()
    st.success(f"✅ Successfully loaded {len(st.session_state.df):,} news articles")
    time.sleep(1)
    st.rerun()

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Number of results", min_value=1, max_value=20, value=5)
    
    # Category filter
    st.markdown("---")
    st.subheader("📁 Filter by Category")
    if 'category' in st.session_state.df.columns:
        categories = ['All Categories'] + sorted(st.session_state.df['category'].dropna().unique().tolist())
        selected_category = st.selectbox(
            "Select category:",
            categories,
            key='category_filter'
        )
    else:
        selected_category = 'All Categories'
    
    st.markdown("---")
    st.subheader("📊 Dataset Info")
    st.metric("Total Articles", f"{len(st.session_state.df):,}")
    if 'category' in st.session_state.df.columns:
        st.metric("Categories", st.session_state.df['category'].nunique())
    
    st.markdown("---")
    st.subheader("💡 Example Queries")
    example_queries = [
        "Stock market crash",
        "Climate change",
        "Sports news",
        "Technology trends",
        "Health updates"
    ]
    for eq in example_queries:
        if st.button(eq, key=eq, use_container_width=True):
            st.session_state.query = eq

# Search interface
col1, col2 = st.columns([4, 1])
with col1:
    query = st.text_input(
        "Enter your search query:",
        value=st.session_state.get('query', ''),
        placeholder="e.g., Stock market hits record high after tech rally",
        label_visibility="collapsed"
    )
with col2:
    search_button = st.button("🔎 Search", type="primary", use_container_width=True)

if search_button and query.strip():
    with st.spinner("Searching..."):
        results = search_similar_news(
            query, 
            st.session_state.ft_model, 
            st.session_state.index, 
            st.session_state.df, 
            top_k
        )
    
    if results:
        st.markdown(f"### 📰 Found {len(results)} similar articles")
        st.markdown("---")
        
        for i, result in enumerate(results, 1):
            # Score color
            score = result['score']
            if score > 0.7:
                score_color = "🟢"
            elif score > 0.5:
                score_color = "🟡"
            else:
                score_color = "🔴"
            
            # Display result
            st.markdown(f"### {i}. {result['headline']}")
            
            col1, col2 = st.columns([3, 1])
            with col1:
                if result['description'] != 'N/A' and pd.notna(result['description']):
                    st.write(result['description'])
                else:
                    st.write("*No description available*")
            
            with col2:
                st.metric("Similarity", f"{score:.2%}", delta=None)
            
            # Category
            if result['category'] != 'N/A':
                st.caption(f"📁 **Category:** {result['category']}")
            
            st.markdown("---")
    else:
        st.warning("No results found. Try a different query.")

elif search_button and not query.strip():
    st.warning("⚠️ Please enter a search query")

# Footer
st.markdown("---")
st.caption("🚀 Powered by FastText embeddings and FAISS vector search | Built with Streamlit")