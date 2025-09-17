"""
Simple Unified Student Assessment System
A working version with clean UI and core functionality.
"""

import streamlit as st
import requests
import base64
from PIL import Image
import io
import json
from datetime import datetime
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Student Assessment System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean, modern CSS
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main header */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    
    /* Chat container */
    .chat-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    /* Message styling */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 5px 20px;
        margin: 1rem 0;
        margin-left: auto;
        max-width: 80%;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 20px 5px;
        margin: 1rem 0;
        margin-right: auto;
        max-width: 85%;
        box-shadow: 0 4px 15px rgba(240, 147, 251, 0.3);
    }
    
    /* Welcome card */
    .welcome-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 10px 30px rgba(240, 147, 251, 0.3);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    
    /* Status indicators */
    .status-success {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    
    .status-warning {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def get_openrouter_response(prompt, image, api_key, model, temperature, max_tokens):
    """Get response from OpenRouter API."""
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501",
        "X-Title": "Student Assessment System"
    }
    
    # Prepare messages
    messages = []
    
    # System message
    system_message = {
        "role": "system",
        "content": """You are an AI assistant specialized in student assessment and educational analysis. 
        You help teachers and educators analyze student work, identify learning concepts, and provide insights about student performance.
        
        When analyzing student responses:
        - Extract key educational concepts being demonstrated
        - Assess the depth of understanding shown
        - Identify specific areas of strength and weakness
        - Provide constructive, actionable feedback
        - Suggest next steps for learning progression
        
        Always be educational, supportive, and focused on learning outcomes."""
    }
    messages.append(system_message)
    
    # Add chat history (last 5 messages)
    for msg in st.session_state.messages[-5:]:
        if msg["role"] != "system":
            messages.append({"role": msg["role"], "content": msg["content"]})
    
    # Prepare current message
    current_message = {"role": "user", "content": prompt}
    
    # Handle image if provided
    if image:
        image_bytes = image.read()
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        image_format = image.type.split('/')[-1] if image.type else 'jpeg'
        
        current_message["content"] = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/{image_format};base64,{image_base64}"}}
        ]
    
    messages.append(current_message)
    
    # Make API request
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False
    }
    
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    
    if response.status_code == 200:
        result = response.json()
        return result["choices"][0]["message"]["content"]
    else:
        error_detail = response.json().get("error", {}).get("message", "Unknown error")
        raise Exception(f"API Error {response.status_code}: {error_detail}")

def display_message(role, content, image=None):
    """Display a chat message."""
    if role == "user":
        st.markdown(f'<div class="user-message">{content}</div>', unsafe_allow_html=True)
        if image:
            st.image(image, caption="📷 Uploaded Image", width=300)
    else:
        st.markdown(f'<div class="assistant-message">{content}</div>', unsafe_allow_html=True)

def chat_interface():
    """Main chat interface."""
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Configuration
    API_KEY = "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"
    MODEL = "openai/gpt-4o-mini"
    TEMPERATURE = 0.7
    MAX_TOKENS = 1000
    
    # Welcome message
    if not st.session_state.messages:
        st.markdown("""
        <div class="welcome-card">
            <h2>🎓 Welcome to Student Assessment System!</h2>
            <p>I'm your AI assistant for educational analysis and student assessment.</p>
            <p><strong>I can help you:</strong></p>
            <p>• Analyze student work and responses</p>
            <p>• Extract learning concepts</p>
            <p>• Identify knowledge gaps</p>
            <p>• Provide educational insights</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Display chat messages
    for message in st.session_state.messages:
        display_message(message["role"], message["content"], message.get("image"))
    
    # Chat input
    col1, col2 = st.columns([3, 1])
    
    with col1:
        uploaded_image = st.file_uploader(
            "📷 Upload student work (optional)", 
            type=["png", "jpg", "jpeg", "gif", "bmp", "webp"],
            help="Upload an image of student work for analysis"
        )
    
    with col2:
        if st.button("🔄 Clear Chat"):
            st.session_state.messages = []
            st.rerun()
    
    # Text input
    prompt = st.chat_input("Ask me about student assessment or upload work for analysis...")
    
    if prompt:
        # Add user message
        user_message = {"role": "user", "content": prompt}
        if uploaded_image:
            user_message["image"] = uploaded_image
        st.session_state.messages.append(user_message)
        
        # Display user message
        display_message("user", prompt, uploaded_image)
        
        # Generate AI response
        with st.spinner("🤔 Analyzing..."):
            try:
                response = get_openrouter_response(
                    prompt, uploaded_image, API_KEY, MODEL, TEMPERATURE, MAX_TOKENS
                )
                
                # Display and save response
                display_message("assistant", response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                
            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                display_message("assistant", error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
        
        st.rerun()

def analytics_dashboard():
    """Simple analytics dashboard."""
    st.markdown("## 📊 Analytics Dashboard")
    
    st.info("📋 Analytics features will be available when the full pipeline is installed.")
    
    # Sample metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Students Analyzed", "0", "0")
    
    with col2:
        st.metric("Concepts Identified", "0", "0")
    
    with col3:
        st.metric("Assessments Complete", "0", "0")
    
    with col4:
        st.metric("System Status", "Ready", "Online")
    
    # Placeholder chart
    st.markdown("### 📈 Sample Analytics")
    
    # Create sample data
    sample_data = pd.DataFrame({
        'Concept': ['Mathematics', 'Science', 'Reading', 'Writing', 'Critical Thinking'],
        'Mastery Level': [0.85, 0.72, 0.91, 0.68, 0.79]
    })
    
    fig = px.bar(sample_data, x='Concept', y='Mastery Level', 
                 title="Sample Concept Mastery Levels",
                 color='Mastery Level', color_continuous_scale='viridis')
    
    st.plotly_chart(fig, use_container_width=True)

def main():
    """Main application."""
    
    # Header
    st.markdown('<h1 class="main-header">🎓 Student Assessment System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 🎯 Navigation")
        
        mode = st.radio(
            "Select Mode",
            ["💬 Chat Interface", "📊 Analytics Dashboard"],
            help="Choose your preferred interface"
        )
        
        st.markdown("---")
        
        # Session info
        st.markdown("## 📊 Session Info")
        if "messages" in st.session_state:
            st.metric("Messages", len(st.session_state.messages))
        
        # System status
        st.markdown('<div class="status-success">✅ System Ready</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Export functionality
        if "messages" in st.session_state and st.session_state.messages:
            chat_data = {
                "timestamp": datetime.now().isoformat(),
                "messages": [{"role": msg["role"], "content": msg["content"]} 
                           for msg in st.session_state.messages],
                "total_messages": len(st.session_state.messages)
            }
            
            st.download_button(
                label="📥 Export Chat",
                data=json.dumps(chat_data, indent=2),
                file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
        
        # Quick tips
        st.markdown("---")
        st.markdown("## 💡 Quick Tips")
        st.markdown("""
        **Chat Mode:**
        - Ask questions about student work
        - Upload images for analysis
        - Get instant AI feedback
        
        **Analytics Mode:**
        - View assessment metrics
        - Explore data visualizations
        - Track progress over time
        """)
    
    # Main content
    if mode == "💬 Chat Interface":
        chat_interface()
    else:
        analytics_dashboard()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: white; padding: 1rem; 
                background: rgba(255, 255, 255, 0.1); border-radius: 10px; margin-top: 2rem;">
        <p>🎓 Student Assessment System - Powered by AI</p>
        <p>Helping educators analyze and improve student learning</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()