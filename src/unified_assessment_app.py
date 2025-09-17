"""
Unified Student Assessment System
Combines the ChatGPT-like interface with comprehensive LLM-NCDM assessment capabilities.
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
from plotly.subplots import make_subplots
import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from run_pipeline import StudentAssessmentPipeline
    from data_processor import DataProcessor
    from llm_concept_extractor import LLMConceptExtractor
    PIPELINE_AVAILABLE = True
except ImportError:
    PIPELINE_AVAILABLE = False
    st.warning("Assessment pipeline not available. Chat mode only.")

# Page configuration
st.set_page_config(
    page_title="Unified Student Assessment System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS for modern, professional interface
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    /* Global styles */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        font-family: 'Inter', sans-serif;
        min-height: 100vh;
        position: relative;
    }
    
    /* Animated background particles */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: 
            radial-gradient(circle at 20% 80%, rgba(120, 119, 198, 0.3) 0%, transparent 50%),
            radial-gradient(circle at 80% 20%, rgba(255, 119, 198, 0.3) 0%, transparent 50%),
            radial-gradient(circle at 40% 40%, rgba(120, 219, 255, 0.3) 0%, transparent 50%);
        animation: float 20s ease-in-out infinite;
        pointer-events: none;
        z-index: -1;
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px) rotate(0deg); }
        33% { transform: translateY(-30px) rotate(120deg); }
        66% { transform: translateY(30px) rotate(240deg); }
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {visibility: hidden;}
    
    /* Main header with enhanced styling */
    .main-header {
        font-size: 3.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 0 4px 8px rgba(0,0,0,0.1);
        letter-spacing: -0.02em;
        position: relative;
        animation: glow 3s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { filter: drop-shadow(0 0 20px rgba(102, 126, 234, 0.3)); }
        to { filter: drop-shadow(0 0 30px rgba(240, 147, 251, 0.4)); }
    }
    
    .main-header::after {
        content: '';
        position: absolute;
        bottom: -10px;
        left: 50%;
        transform: translateX(-50%);
        width: 100px;
        height: 4px;
        background: linear-gradient(90deg, #667eea, #f093fb);
        border-radius: 2px;
        animation: pulse 2s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 0.6; transform: translateX(-50%) scaleX(1); }
        50% { opacity: 1; transform: translateX(-50%) scaleX(1.2); }
    }
    
    /* Enhanced chat container */
    .chat-container {
        max-width: 1200px;
        margin: 0 auto;
        padding: 2.5rem;
        background: rgba(255, 255, 255, 0.95);
        border-radius: 32px;
        box-shadow: 
            0 32px 64px rgba(0,0,0,0.12),
            0 0 0 1px rgba(255,255,255,0.05),
            inset 0 1px 0 rgba(255,255,255,0.1);
        backdrop-filter: blur(40px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        position: relative;
        overflow: hidden;
    }
    
    .chat-container::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.5), transparent);
    }
    
    /* Enhanced sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        border-radius: 0 32px 32px 0;
        box-shadow: 4px 0 20px rgba(0,0,0,0.1);
    }
    
    .css-1d391kg .css-1v0mbdj {
        background: transparent;
    }
    
    /* Enhanced metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f8f9ff 0%, #e8f0ff 100%);
        border-radius: 20px;
        padding: 2rem;
        margin: 1.5rem 0;
        border: 1px solid rgba(102, 126, 234, 0.1);
        box-shadow: 
            0 8px 32px rgba(102, 126, 234, 0.1),
            0 1px 0 rgba(255, 255, 255, 0.5);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #667eea, #f093fb);
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 
            0 16px 48px rgba(102, 126, 234, 0.15),
            0 1px 0 rgba(255, 255, 255, 0.5);
    }
    
    /* Enhanced status indicators */
    .api-status {
        padding: 1.5rem 2rem;
        border-radius: 20px;
        margin: 1.5rem 0;
        font-weight: 600;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        text-align: center;
        font-size: 1rem;
        position: relative;
        overflow: hidden;
        transition: all 0.3s ease;
    }
    
    .api-status::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: left 0.5s;
    }
    
    .api-status:hover::before {
        left: 100%;
    }
    
    .api-status.success {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        border: none;
    }
    
    .api-status.warning {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        border: none;
    }
    
    .api-status.error {
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        color: white;
        border: none;
    }
    
    /* Enhanced button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 20px;
        padding: 1rem 2.5rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 
            0 8px 32px rgba(102, 126, 234, 0.3),
            0 1px 0 rgba(255, 255, 255, 0.1) inset;
        position: relative;
        overflow: hidden;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: left 0.5s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 
            0 12px 40px rgba(102, 126, 234, 0.4),
            0 1px 0 rgba(255, 255, 255, 0.1) inset;
    }
    
    .stButton > button:hover::before {
        left: 100%;
    }
    
    .stButton > button:active {
        transform: translateY(0px);
    }
    
    /* Enhanced file uploader */
    .stFileUploader > div {
        border-radius: 20px;
        border: 2px dashed #667eea;
        background: rgba(102, 126, 234, 0.03);
        transition: all 0.3s ease;
        padding: 2rem;
        position: relative;
    }
    
    .stFileUploader > div:hover {
        background: rgba(102, 126, 234, 0.08);
        border-color: #5a6fd8;
        transform: scale(1.02);
    }
    
    /* Enhanced chat input */
    .stChatInput > div > div > div > div {
        border-radius: 32px;
        border: 2px solid rgba(102, 126, 234, 0.2);
        background: rgba(255, 255, 255, 0.9);
        box-shadow: 
            0 8px 32px rgba(0,0,0,0.08),
            0 1px 0 rgba(255, 255, 255, 0.5) inset;
        transition: all 0.3s ease;
        backdrop-filter: blur(20px);
    }
    
    .stChatInput > div > div > div > div:focus-within {
        border-color: #667eea;
        box-shadow: 
            0 0 0 4px rgba(102, 126, 234, 0.1),
            0 8px 32px rgba(102, 126, 234, 0.2),
            0 1px 0 rgba(255, 255, 255, 0.5) inset;
        transform: translateY(-2px);
    }
    
    /* Enhanced welcome card */
    .welcome-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white;
        padding: 3rem;
        border-radius: 32px;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 
            0 20px 60px rgba(102, 126, 234, 0.3),
            0 1px 0 rgba(255, 255, 255, 0.1) inset;
        border: 1px solid rgba(255, 255, 255, 0.2);
        position: relative;
        overflow: hidden;
        animation: welcomeFloat 6s ease-in-out infinite;
    }
    
    @keyframes welcomeFloat {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    .welcome-card::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(255,255,255,0.1), transparent);
        animation: shine 3s linear infinite;
    }
    
    @keyframes shine {
        0% { transform: translateX(-100%) translateY(-100%) rotate(45deg); }
        100% { transform: translateX(100%) translateY(100%) rotate(45deg); }
    }
    
    .welcome-card h3 {
        font-size: 2.2rem;
        margin-bottom: 1.5rem;
        font-weight: 700;
        position: relative;
        z-index: 1;
    }
    
    .welcome-card p {
        font-size: 1.2rem;
        line-height: 1.7;
        margin-bottom: 1rem;
        opacity: 0.95;
        position: relative;
        z-index: 1;
    }
    
    /* Enhanced tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background: rgba(255, 255, 255, 0.1);
        padding: 8px;
        border-radius: 20px;
        backdrop-filter: blur(20px);
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 56px;
        padding: 0 24px;
        background: transparent;
        border-radius: 16px;
        color: rgba(255, 255, 255, 0.7);
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        border: 1px solid transparent;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(255, 255, 255, 0.1);
        color: rgba(255, 255, 255, 0.9);
    }
    
    .stTabs [aria-selected="true"] {
        background: rgba(255, 255, 255, 0.2);
        color: white;
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    }
    
    /* Enhanced metrics */
    .stMetric {
        background: rgba(255, 255, 255, 0.1);
        padding: 1.5rem;
        border-radius: 16px;
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        transition: all 0.3s ease;
    }
    
    .stMetric:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    
    /* Enhanced radio buttons */
    .stRadio > div {
        background: rgba(255, 255, 255, 0.1);
        padding: 1rem;
        border-radius: 16px;
        backdrop-filter: blur(20px);
    }
    
    /* Enhanced selectbox */
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 16px;
        border: 2px solid rgba(102, 126, 234, 0.2);
        backdrop-filter: blur(20px);
    }
    
    /* Loading spinner enhancement */
    .stSpinner > div {
        border-color: #667eea transparent #f093fb transparent;
        border-width: 4px;
        animation: spin 1s linear infinite, colorShift 3s ease-in-out infinite;
    }
    
    @keyframes colorShift {
        0%, 100% { filter: hue-rotate(0deg); }
        50% { filter: hue-rotate(180deg); }
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .chat-container {
            padding: 2rem;
            margin: 1rem;
            border-radius: 24px;
        }
        
        .main-header {
            font-size: 2.5rem;
        }
        
        .welcome-card {
            padding: 2.5rem;
            margin: 1.5rem 0;
        }
        
        .welcome-card h3 {
            font-size: 1.8rem;
        }
        
        .welcome-card p {
            font-size: 1.1rem;
        }
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea, #f093fb);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #5a6fd8, #e084e8);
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
        "X-Title": "Unified Student Assessment System"
    }
    
    # Prepare messages
    messages = []
    
    # Enhanced system message for educational context
    system_message = {
        "role": "system",
        "content": """You are an advanced AI assistant specialized in comprehensive student assessment and educational analysis. 
        You combine traditional assessment methods with modern AI capabilities to provide deep insights into student learning.
        
        Your capabilities include:
        - Analyzing student work (text and images) for concept understanding
        - Identifying learning gaps and misconceptions
        - Providing detailed cognitive assessments
        - Suggesting personalized learning interventions
        - Evaluating concept mastery levels
        - Generating educational recommendations
        
        When analyzing student responses:
        - Extract key educational concepts being demonstrated
        - Assess the depth of understanding shown
        - Identify specific areas of strength and weakness
        - Provide constructive, actionable feedback
        - Suggest next steps for learning progression
        
        When working with images:
        - Analyze mathematical work, diagrams, written responses
        - Look for problem-solving strategies and reasoning
        - Identify conceptual understanding vs procedural knowledge
        - Note presentation and communication skills
        
        Always be:
        - Educational and supportive
        - Specific in your analysis
        - Constructive in feedback
        - Focused on learning outcomes
        - Encouraging while honest about areas for improvement
        """
    }
    messages.append(system_message)
    
    # Add chat history (last 10 messages to avoid token limits)
    for msg in st.session_state.messages[-10:]:
        if msg["role"] != "system":
            messages.append({"role": msg["role"], "content": msg["content"]})
    
    # Prepare current message
    current_message = {"role": "user", "content": prompt}
    
    # Handle image if provided
    if image:
        # Convert image to base64
        image_bytes = image.read()
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Determine image format
        image_format = image.type.split('/')[-1] if image.type else 'jpeg'
        
        # Add image to message content
        current_message["content"] = [
            {
                "type": "text",
                "text": prompt
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/{image_format};base64,{image_base64}"
                }
            }
        ]
    
    messages.append(current_message)
    
    # Prepare request payload
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False
    }
    
    # Make API request
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    
    if response.status_code == 200:
        result = response.json()
        return result["choices"][0]["message"]["content"]
    else:
        error_detail = response.json().get("error", {}).get("message", "Unknown error")
        raise Exception(f"API Error {response.status_code}: {error_detail}")

def display_chat_message(role, content, image=None):
    """Display a chat message with enhanced styling and animations."""
    try:
        if role == "user":
            avatar = "👨‍🎓"
            gradient = "linear-gradient(135deg, #667eea 0%, #764ba2 100%)"
            avatar_gradient = "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)"
            alignment = "margin-left: auto;"
            message_width = "85%"
            border_radius = "24px 24px 8px 24px"
            animation_delay = "0.1s"
        else:
            avatar = "🤖"
            gradient = "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)"
            avatar_gradient = "linear-gradient(135deg, #fa709a 0%, #fee140 100%)"
            alignment = "margin-right: auto;"
            message_width = "90%"
            border_radius = "24px 24px 24px 8px"
            animation_delay = "0.2s"
        
        with st.container():
            # Create message container with animation
            st.markdown(f"""
            <div style="
                display: flex;
                align-items: flex-start;
                gap: 16px;
                margin: 1.5rem 0;
                animation: slideIn 0.5s ease-out {animation_delay} both;
                opacity: 0;
            ">
                <!-- Avatar -->
                <div style="
                    width: 52px; 
                    height: 52px; 
                    border-radius: 50%; 
                    background: {avatar_gradient}; 
                    color: white; 
                    display: flex; 
                    align-items: center; 
                    justify-content: center; 
                    font-size: 1.4rem;
                    box-shadow: 
                        0 8px 32px rgba(0,0,0,0.15),
                        0 0 0 3px rgba(255,255,255,0.2);
                    transition: all 0.3s ease;
                    animation: avatarPulse 2s ease-in-out infinite;
                    flex-shrink: 0;
                ">
                    {avatar}
                </div>
                
                <!-- Message Content -->
                <div style="
                    background: {gradient}; 
                    color: white;
                    padding: 1.5rem 2rem; 
                    border-radius: {border_radius}; 
                    {alignment}
                    max-width: {message_width};
                    box-shadow: 
                        0 8px 32px rgba(0,0,0,0.15),
                        0 1px 0 rgba(255,255,255,0.1) inset;
                    transition: all 0.3s ease;
                    line-height: 1.7;
                    font-size: 1rem;
                    border: 1px solid rgba(255,255,255,0.1);
                    position: relative;
                    overflow: hidden;
                ">
                    <!-- Shine effect -->
                    <div style="
                        position: absolute;
                        top: 0;
                        left: -100%;
                        width: 100%;
                        height: 100%;
                        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
                        animation: messageShine 3s ease-in-out infinite;
                    "></div>
                    
                    <!-- Content -->
                    <div style="position: relative; z-index: 1;">
                        {html.escape(str(content))}
                    </div>
                </div>
            </div>
            
            <style>
                @keyframes slideIn {{
                    from {{
                        opacity: 0;
                        transform: translateY(20px);
                    }}
                    to {{
                        opacity: 1;
                        transform: translateY(0);
                    }}
                }}
                
                @keyframes avatarPulse {{
                    0%, 100% {{ 
                        transform: scale(1);
                        box-shadow: 0 8px 32px rgba(0,0,0,0.15), 0 0 0 3px rgba(255,255,255,0.2);
                    }}
                    50% {{ 
                        transform: scale(1.05);
                        box-shadow: 0 12px 40px rgba(0,0,0,0.2), 0 0 0 4px rgba(255,255,255,0.3);
                    }}
                }}
                
                @keyframes messageShine {{
                    0% {{ left: -100%; }}
                    50% {{ left: 100%; }}
                    100% {{ left: 100%; }}
                }}
            </style>
            """, unsafe_allow_html=True)
            
            # Display image if present
            if image and role == "user":
                try:
                    st.markdown("""
                    <div style="
                        margin: 1rem 0 1rem 68px;
                        padding: 1rem;
                        background: rgba(255, 255, 255, 0.1);
                        border-radius: 16px;
                        backdrop-filter: blur(20px);
                        border: 1px solid rgba(255, 255, 255, 0.2);
                    ">
                    """, unsafe_allow_html=True)
                    
                    st.image(
                        image, 
                        caption="📷 Uploaded Student Work", 
                        width=320, 
                        use_container_width=False
                    )
                    
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"Error displaying image: {str(e)}")
                
    except Exception as e:
        st.error(f"Error displaying message: {str(e)}")
        # Fallback to simple display
        st.write(f"**{role.title()}:** {content}")

@st.cache_data
def load_pipeline_results():
    """Load results from the assessment pipeline."""
    reports_dir = Path("reports")
    
    if not reports_dir.exists():
        return None
    
    results = {}
    
    # Load available files
    file_mappings = {
        'student_mastery': 'student_mastery.csv',
        'item_difficulty': 'item_difficulty.csv',
        'final_report': 'final_report.json',
        'performance_analysis': 'performance_analysis.json',
        'concept_universe': 'concept_universe.json',
        'q_matrix_raw': 'q_matrix_raw.csv',
        'q_matrix_optimized': 'q_matrix_optimized.csv'
    }
    
    for key, filename in file_mappings.items():
        filepath = reports_dir / filename
        if filepath.exists():
            try:
                if filename.endswith('.csv'):
                    results[key] = pd.read_csv(filepath, index_col=0)
                elif filename.endswith('.json'):
                    with open(filepath, 'r') as f:
                        results[key] = json.load(f)
            except Exception as e:
                st.error(f"Error loading {filename}: {e}")
    
    return results

def chat_interface():
    """Main chat interface for student assessment."""
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Pre-configured settings
    API_KEY = ""  # Add your OpenRouter API key here
    MODEL = "openai/gpt-4o-mini"
    TEMPERATURE = 0.7
    MAX_TOKENS = 1500
    
    # Enhanced welcome message if no messages yet
    if not st.session_state.messages:
        st.markdown("""
        <div class="welcome-card">
            <div style="font-size: 3rem; margin-bottom: 1rem; animation: bounce 2s ease-in-out infinite;">🎓</div>
            <h3>Welcome to the Unified Assessment System!</h3>
            <p>I'm your intelligent AI assistant for comprehensive student assessment analysis.</p>
            <p>✨ I can analyze student work, extract learning concepts, identify knowledge gaps, and provide detailed educational insights.</p>
            
            <div style="
                background: rgba(255, 255, 255, 0.1);
                padding: 1.5rem;
                border-radius: 16px;
                margin: 1.5rem 0;
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255, 255, 255, 0.2);
            ">
                <p style="font-weight: 600; margin-bottom: 1rem;">🚀 Try asking:</p>
                <div style="text-align: left; max-width: 600px; margin: 0 auto;">
                    <p>💡 "Analyze this student's problem-solving approach"</p>
                    <p>🎯 "What concepts does this student need help with?"</p>
                    <p>📊 "Evaluate the depth of understanding in this response"</p>
                    <p>🖼️ "Analyze this handwritten math solution" (with image)</p>
                </div>
            </div>
            
            <div style="
                display: flex;
                justify-content: center;
                gap: 1rem;
                margin-top: 2rem;
                flex-wrap: wrap;
            ">
                <div style="
                    background: rgba(255, 255, 255, 0.1);
                    padding: 0.8rem 1.5rem;
                    border-radius: 20px;
                    font-size: 0.9rem;
                    backdrop-filter: blur(20px);
                    border: 1px solid rgba(255, 255, 255, 0.2);
                ">📝 Text Analysis</div>
                <div style="
                    background: rgba(255, 255, 255, 0.1);
                    padding: 0.8rem 1.5rem;
                    border-radius: 20px;
                    font-size: 0.9rem;
                    backdrop-filter: blur(20px);
                    border: 1px solid rgba(255, 255, 255, 0.2);
                ">🖼️ Image Analysis</div>
                <div style="
                    background: rgba(255, 255, 255, 0.1);
                    padding: 0.8rem 1.5rem;
                    border-radius: 20px;
                    font-size: 0.9rem;
                    backdrop-filter: blur(20px);
                    border: 1px solid rgba(255, 255, 255, 0.2);
                ">🧠 Concept Extraction</div>
            </div>
        </div>
        
        <style>
            @keyframes bounce {
                0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
                40% { transform: translateY(-10px); }
                60% { transform: translateY(-5px); }
            }
        </style>
        """, unsafe_allow_html=True)
    
    # Display chat messages
    for message in st.session_state.messages:
        display_chat_message(
            message["role"], 
            message["content"], 
            message.get("image")
        )
    
    # Chat input section
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Image upload
        uploaded_image = st.file_uploader(
            "📷 Upload student work (optional)", 
            type=["png", "jpg", "jpeg", "gif", "bmp", "webp"],
            help="Upload an image of student work for visual analysis"
        )
    
    with col2:
        # Quick analysis buttons
        if st.button("🔍 Quick Concept Analysis"):
            if st.session_state.messages:
                prompt = "Based on our conversation, provide a summary of the key educational concepts discussed and any learning gaps identified."
                st.session_state.messages.append({"role": "user", "content": prompt})
                st.rerun()
    
    # Text input
    prompt = st.chat_input("Ask me anything about student assessment, upload work for analysis, or request educational insights...")
    
    if prompt:
        # Add user message to chat history
        user_message = {"role": "user", "content": prompt}
        if uploaded_image:
            user_message["image"] = uploaded_image
        st.session_state.messages.append(user_message)
        
        # Display user message
        display_chat_message("user", prompt, uploaded_image)
        
        # Generate AI response
        with st.spinner("🧠 Analyzing and generating insights..."):
            try:
                response = get_openrouter_response(
                    prompt, 
                    uploaded_image, 
                    API_KEY, 
                    MODEL, 
                    TEMPERATURE, 
                    MAX_TOKENS
                )
                
                # Display assistant response
                display_chat_message("assistant", response)
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})
                
            except requests.exceptions.Timeout:
                error_msg = "⏰ **Timeout Error:** The analysis took too long. Please try again."
                display_chat_message("assistant", error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
            except requests.exceptions.ConnectionError:
                error_msg = "🌐 **Connection Error:** Please check your internet connection and try again."
                display_chat_message("assistant", error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
            except Exception as e:
                error_msg = f"❌ **Error:** {str(e)}"
                display_chat_message("assistant", error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
        
        # Clear the uploaded image after processing
        if uploaded_image:
            st.rerun()

def analytics_dashboard():
    """Analytics dashboard for comprehensive assessment data."""
    
    # Load or run pipeline
    col1, col2 = st.columns([3, 1])
    
    with col2:
        if PIPELINE_AVAILABLE and st.button("🚀 Run Assessment Pipeline", type="primary"):
            with st.spinner("Running comprehensive assessment pipeline..."):
                try:
                    pipeline = StudentAssessmentPipeline()
                    results = pipeline.run_complete_pipeline()
                    st.success("Assessment pipeline completed successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Pipeline failed: {e}")
    
    # Load results
    results = load_pipeline_results()
    
    if not results:
        st.warning("No assessment data available.")
        if PIPELINE_AVAILABLE:
            st.info("Click 'Run Assessment Pipeline' to generate comprehensive analysis data.")
        else:
            st.info("Assessment pipeline not available. Please ensure all dependencies are installed.")
        return
    
    # Dashboard tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "👥 Students", "🧠 Concepts", "📋 Q-Matrix"])
    
    with tab1:
        display_overview_dashboard(results)
    
    with tab2:
        display_student_dashboard(results)
    
    with tab3:
        display_concept_dashboard(results)
    
    with tab4:
        display_qmatrix_dashboard(results)

def display_overview_dashboard(results):
    """Display overview dashboard."""
    st.subheader("📈 Assessment Overview")
    
    # Key metrics
    if 'final_report' in results:
        report = results['final_report']
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Students", report['data_summary']['n_students'])
        
        with col2:
            st.metric("Total Questions", report['data_summary']['n_questions'])
        
        with col3:
            st.metric("Concepts Identified", report['n_concepts'])
        
        with col4:
            if 'accuracy' in report['model_performance']:
                st.metric("Model Accuracy", f"{report['model_performance']['accuracy']:.3f}")
    
    # Overall mastery distribution
    if 'student_mastery' in results:
        st.subheader("Overall Mastery Distribution")
        student_mastery_df = results['student_mastery']
        
        fig = px.histogram(
            student_mastery_df,
            x='Overall_Mastery',
            nbins=20,
            title="Distribution of Overall Student Mastery",
            labels={'Overall_Mastery': 'Overall Mastery Level', 'count': 'Number of Students'}
        )
        
        fig.add_vline(
            x=student_mastery_df['Overall_Mastery'].mean(),
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {student_mastery_df['Overall_Mastery'].mean():.3f}"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Concept mastery heatmap
        st.subheader("Student-Concept Mastery Heatmap")
        concept_cols = [col for col in student_mastery_df.columns 
                       if col not in ['Overall_Mastery', 'Strongest_Concept', 'Weakest_Concept']]
        
        mastery_data = student_mastery_df[concept_cols]
        
        fig = px.imshow(
            mastery_data.T,
            labels=dict(x="Students", y="Concepts", color="Mastery Level"),
            x=mastery_data.index,
            y=concept_cols,
            color_continuous_scale="RdYlBu_r",
            aspect="auto"
        )
        
        fig.update_layout(
            title="Student Concept Mastery Heatmap",
            xaxis_title="Students",
            yaxis_title="Concepts",
            height=600
        )
        
        st.plotly_chart(fig, use_container_width=True)

def display_student_dashboard(results):
    """Display student analysis dashboard."""
    st.subheader("👥 Individual Student Analysis")
    
    if 'student_mastery' not in results:
        st.error("Student mastery data not available.")
        return
    
    student_mastery_df = results['student_mastery']
    students = list(student_mastery_df.index)
    
    # Student selector
    selected_student = st.selectbox("Select Student for Detailed Analysis", students)
    
    if selected_student:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Student radar chart
            student_data = student_mastery_df.loc[selected_student]
            concept_cols = [col for col in student_mastery_df.columns 
                           if col not in ['Overall_Mastery', 'Strongest_Concept', 'Weakest_Concept']]
            
            concepts = concept_cols
            values = [student_data[col] for col in concepts]
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=concepts,
                fill='toself',
                name=selected_student,
                line_color='blue'
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                title=f"Concept Mastery Profile: {selected_student}",
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Student metrics
            st.subheader("Student Performance Metrics")
            st.metric("Overall Mastery", f"{student_data['Overall_Mastery']:.3f}")
            st.metric("Strongest Concept", student_data['Strongest_Concept'])
            st.metric("Weakest Concept", student_data['Weakest_Concept'])
            
            # Recommendations
            if 'performance_analysis' in results:
                performance_analysis = results['performance_analysis']
                recommendations = performance_analysis['student_recommendations'].get(selected_student, {})
                
                if recommendations:
                    st.subheader("🎯 Personalized Recommendations")
                    
                    priority_interventions = recommendations.get('priority_interventions', [])
                    if priority_interventions:
                        st.write("**Priority Interventions:**")
                        for intervention in priority_interventions:
                            st.markdown(f"""
                            <div class="metric-card">
                                <strong>{intervention['concept']}</strong><br>
                                Mastery Level: {intervention['mastery_level']:.3f}<br>
                                Urgency: {intervention['urgency']}
                            </div>
                            """, unsafe_allow_html=True)

def display_concept_dashboard(results):
    """Display concept analysis dashboard."""
    st.subheader("🧠 Concept Analysis")
    
    if 'performance_analysis' not in results:
        st.error("Performance analysis data not available.")
        return
    
    performance_analysis = results['performance_analysis']
    concept_stats = performance_analysis['concept_stats']
    
    # Concept difficulty overview
    concepts = list(concept_stats.keys())
    avg_mastery = [concept_stats[c]['avg_mastery'] for c in concepts]
    students_struggling = [concept_stats[c]['students_struggling'] for c in concepts]
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Average Concept Mastery', 'Students Struggling by Concept'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Average mastery bar chart
    fig.add_trace(
        go.Bar(x=concepts, y=avg_mastery, name="Avg Mastery", marker_color='lightblue'),
        row=1, col=1
    )
    
    # Students struggling bar chart
    fig.add_trace(
        go.Bar(x=concepts, y=students_struggling, name="Students Struggling", marker_color='lightcoral'),
        row=1, col=2
    )
    
    fig.update_layout(
        title="Concept Analysis Overview",
        height=500,
        showlegend=False
    )
    
    fig.update_xaxes(tickangle=45)
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed concept statistics
    st.subheader("Detailed Concept Statistics")
    concept_df = pd.DataFrame(concept_stats).T
    concept_df.columns = ['Avg Mastery', 'Std Mastery', 'Students Mastered', 'Students Struggling']
    concept_df = concept_df.round(3)
    
    st.dataframe(concept_df, use_container_width=True)

def display_qmatrix_dashboard(results):
    """Display Q-matrix analysis dashboard."""
    st.subheader("📋 Q-Matrix Analysis")
    
    # Q-matrix selector
    qmatrix_type = st.selectbox(
        "Select Q-Matrix Type",
        ["Raw", "Optimized"]
    )
    
    qmatrix_key = f'q_matrix_{qmatrix_type.lower()}'
    
    if qmatrix_key in results:
        qmatrix = results[qmatrix_key]
        
        # Q-matrix heatmap
        st.subheader(f"{qmatrix_type} Q-Matrix Visualization")
        
        fig = px.imshow(
            qmatrix.T,
            labels=dict(x="Questions", y="Concepts", color="Q-Value"),
            color_continuous_scale="Blues",
            aspect="auto"
        )
        
        fig.update_layout(
            title=f"{qmatrix_type} Q-Matrix",
            height=600
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Q-matrix statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Q-Matrix Statistics")
            st.metric("Shape", f"{qmatrix.shape[0]} × {qmatrix.shape[1]}")
            st.metric("Sparsity", f"{(qmatrix == 0).sum().sum() / qmatrix.size:.3f}")
            st.metric("Average Q-Value", f"{qmatrix.values.mean():.3f}")
        
        with col2:
            st.subheader("Coverage Statistics")
            concepts_per_question = (qmatrix > 0).sum(axis=1)
            questions_per_concept = (qmatrix > 0).sum(axis=0)
            
            st.metric("Avg Concepts per Question", f"{concepts_per_question.mean():.2f}")
            st.metric("Avg Questions per Concept", f"{questions_per_concept.mean():.2f}")
    else:
        st.error(f"{qmatrix_type} Q-matrix not available.")

def main():
    """Main application."""
    
    # Enhanced header with animations
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <h1 class="main-header">🎓 Unified Student Assessment System</h1>
        <div style="
            font-size: 1.2rem;
            color: rgba(255, 255, 255, 0.9);
            font-weight: 500;
            margin-top: 1rem;
            text-shadow: 0 2px 4px rgba(0,0,0,0.3);
            animation: fadeInUp 1s ease-out 0.5s both;
        ">
            AI-Powered Chat Interface + Comprehensive LLM-NCDM Assessment Analytics
        </div>
        <div style="
            display: flex;
            justify-content: center;
            gap: 2rem;
            margin-top: 1.5rem;
            flex-wrap: wrap;
            animation: fadeInUp 1s ease-out 0.7s both;
        ">
            <div style="
                background: rgba(255, 255, 255, 0.1);
                padding: 0.5rem 1rem;
                border-radius: 20px;
                font-size: 0.9rem;
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255, 255, 255, 0.2);
                transition: all 0.3s ease;
            " onmouseover="this.style.transform='translateY(-2px)'; this.style.boxShadow='0 8px 32px rgba(0,0,0,0.2)'"
               onmouseout="this.style.transform='translateY(0)'; this.style.boxShadow='none'">
                🤖 AI-Powered
            </div>
            <div style="
                background: rgba(255, 255, 255, 0.1);
                padding: 0.5rem 1rem;
                border-radius: 20px;
                font-size: 0.9rem;
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255, 255, 255, 0.2);
                transition: all 0.3s ease;
            " onmouseover="this.style.transform='translateY(-2px)'; this.style.boxShadow='0 8px 32px rgba(0,0,0,0.2)'"
               onmouseout="this.style.transform='translateY(0)'; this.style.boxShadow='none'">
                📊 Analytics
            </div>
            <div style="
                background: rgba(255, 255, 255, 0.1);
                padding: 0.5rem 1rem;
                border-radius: 20px;
                font-size: 0.9rem;
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255, 255, 255, 0.2);
                transition: all 0.3s ease;
            " onmouseover="this.style.transform='translateY(-2px)'; this.style.boxShadow='0 8px 32px rgba(0,0,0,0.2)'"
               onmouseout="this.style.transform='translateY(0)'; this.style.boxShadow='none'">
                🎯 Real-time
            </div>
        </div>
    </div>
    
    <style>
        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(30px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
    </style>
    """, unsafe_allow_html=True)
    
    # Enhanced sidebar with better styling
    with st.sidebar:
        # Sidebar header
        st.markdown("""
        <div style="
            text-align: center;
            padding: 1.5rem 0;
            margin-bottom: 1rem;
        ">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🎓</div>
            <h2 style="
                color: white;
                font-size: 1.3rem;
                font-weight: 600;
                margin: 0;
                text-shadow: 0 2px 4px rgba(0,0,0,0.3);
            ">Assessment Hub</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Mode selector with enhanced styling
        st.markdown("### 🎯 System Modes")
        mode = st.radio(
            "Select Mode",
            ["💬 Interactive Chat", "📊 Analytics Dashboard"],
            help="Choose between chat interface or comprehensive analytics"
        )
        
        st.markdown("---")
        
        # Session info with enhanced metrics
        st.markdown("### 📊 Session Info")
        
        col1, col2 = st.columns(2)
        with col1:
            if "messages" in st.session_state:
                st.metric(
                    label="Messages",
                    value=len(st.session_state.messages),
                    delta=f"+{len([m for m in st.session_state.messages if m['role'] == 'user'])}" if st.session_state.messages else None
                )
        
        with col2:
            # Calculate session time (mock for now)
            st.metric(
                label="Session",
                value="Active",
                delta="Online"
            )
        
        # Enhanced pipeline status
        if PIPELINE_AVAILABLE:
            st.markdown("""
            <div class="api-status success">
                <div style="font-size: 1.2rem; margin-bottom: 0.5rem;">✅</div>
                <div style="font-weight: 700;">Full System Ready</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">Chat + Analytics Available</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="api-status warning">
                <div style="font-size: 1.2rem; margin-bottom: 0.5rem;">⚠️</div>
                <div style="font-weight: 700;">Chat Mode Only</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">Install Ollama for full features</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Enhanced action buttons
        st.markdown("### ⚡ Quick Actions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Clear", help="Clear chat history", use_container_width=True):
                if "messages" in st.session_state:
                    st.session_state.messages = []
                    st.success("Chat cleared!")
                    st.rerun()
        
        with col2:
            if "messages" in st.session_state and st.session_state.messages:
                # Export chat data
                serializable_messages = []
                for msg in st.session_state.messages:
                    serializable_msg = {
                        "role": msg["role"],
                        "content": msg["content"],
                        "timestamp": datetime.now().isoformat()
                    }
                    if "image" in msg and msg["image"] is not None:
                        serializable_msg["has_image"] = True
                        serializable_msg["image_name"] = getattr(msg["image"], 'name', 'uploaded_image')
                    serializable_messages.append(serializable_msg)
                
                chat_data = {
                    "session_id": f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    "timestamp": datetime.now().isoformat(),
                    "messages": serializable_messages,
                    "system": "Unified Student Assessment System",
                    "mode": mode,
                    "total_messages": len(serializable_messages)
                }
                
                st.download_button(
                    label="📥 Export",
                    data=json.dumps(chat_data, indent=2),
                    file_name=f"assessment_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    help="Download chat history",
                    use_container_width=True
                )
        
        # Enhanced system features
        st.markdown("---")
        st.markdown("### 💡 System Features")
        
        # Feature cards
        if mode == "💬 Interactive Chat":
            st.markdown("""
            <div style="
                background: rgba(255, 255, 255, 0.1);
                padding: 1rem;
                border-radius: 12px;
                margin: 0.5rem 0;
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255, 255, 255, 0.2);
            ">
                <div style="font-weight: 600; margin-bottom: 0.5rem;">🤖 AI Analysis</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">Real-time assessment and feedback</div>
            </div>
            
            <div style="
                background: rgba(255, 255, 255, 0.1);
                padding: 1rem;
                border-radius: 12px;
                margin: 0.5rem 0;
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255, 255, 255, 0.2);
            ">
                <div style="font-weight: 600; margin-bottom: 0.5rem;">🖼️ Image Analysis</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">Upload and analyze student work</div>
            </div>
            
            <div style="
                background: rgba(255, 255, 255, 0.1);
                padding: 1rem;
                border-radius: 12px;
                margin: 0.5rem 0;
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255, 255, 255, 0.2);
            ">
                <div style="font-weight: 600; margin-bottom: 0.5rem;">🧠 Concept Extraction</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">Identify learning concepts automatically</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="
                background: rgba(255, 255, 255, 0.1);
                padding: 1rem;
                border-radius: 12px;
                margin: 0.5rem 0;
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255, 255, 255, 0.2);
            ">
                <div style="font-weight: 600; margin-bottom: 0.5rem;">📊 Comprehensive Pipeline</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">Full LLM-NCDM assessment</div>
            </div>
            
            <div style="
                background: rgba(255, 255, 255, 0.1);
                padding: 1rem;
                border-radius: 12px;
                margin: 0.5rem 0;
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255, 255, 255, 0.2);
            ">
                <div style="font-weight: 600; margin-bottom: 0.5rem;">📈 Student Modeling</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">Advanced mastery analysis</div>
            </div>
            
            <div style="
                background: rgba(255, 255, 255, 0.1);
                padding: 1rem;
                border-radius: 12px;
                margin: 0.5rem 0;
                backdrop-filter: blur(20px);
                border: 1px solid rgba(255, 255, 255, 0.2);
            ">
                <div style="font-weight: 600; margin-bottom: 0.5rem;">🎯 Interactive Viz</div>
                <div style="font-size: 0.85rem; opacity: 0.9;">Charts, heatmaps, and insights</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style="
            text-align: center;
            padding: 1rem 0;
            font-size: 0.8rem;
            opacity: 0.7;
        ">
            <div>🎓 Unified Assessment System</div>
            <div style="margin-top: 0.5rem;">Powered by AI & Educational Analytics</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Main content area
    if mode == "💬 Interactive Chat":
        chat_interface()
    else:
        analytics_dashboard()
    
    # Enhanced footer
    st.markdown("---")
    st.markdown("""
    <div style="
        text-align: center; 
        color: rgba(255, 255, 255, 0.9); 
        margin-top: 3rem; 
        padding: 2rem; 
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.1) 0%, rgba(255, 255, 255, 0.05) 100%); 
        border-radius: 24px; 
        backdrop-filter: blur(20px); 
        border: 1px solid rgba(255, 255, 255, 0.2);
        position: relative;
        overflow: hidden;
    ">
        <!-- Background decoration -->
        <div style="
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.03) 0%, transparent 70%);
            animation: rotate 20s linear infinite;
        "></div>
        
        <!-- Content -->
        <div style="position: relative; z-index: 1;">
            <div style="font-size: 2rem; margin-bottom: 1rem; animation: pulse 2s ease-in-out infinite;">🎓</div>
            <h3 style="
                font-size: 1.4rem; 
                font-weight: 600; 
                margin-bottom: 0.5rem;
                background: linear-gradient(135deg, #667eea, #f093fb);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            ">Unified Student Assessment System</h3>
            <p style="font-size: 1rem; opacity: 0.8; margin-bottom: 1.5rem;">
                Combining AI Chat Interface with Comprehensive Educational Analytics
            </p>
            
            <div style="
                display: flex;
                justify-content: center;
                gap: 2rem;
                margin-top: 1.5rem;
                flex-wrap: wrap;
            ">
                <div style="
                    display: flex;
                    align-items: center;
                    gap: 0.5rem;
                    font-size: 0.9rem;
                    opacity: 0.7;
                ">
                    <span>🤖</span>
                    <span>AI-Powered</span>
                </div>
                <div style="
                    display: flex;
                    align-items: center;
                    gap: 0.5rem;
                    font-size: 0.9rem;
                    opacity: 0.7;
                ">
                    <span>📊</span>
                    <span>Data-Driven</span>
                </div>
                <div style="
                    display: flex;
                    align-items: center;
                    gap: 0.5rem;
                    font-size: 0.9rem;
                    opacity: 0.7;
                ">
                    <span>🎯</span>
                    <span>Educational Focus</span>
                </div>
                <div style="
                    display: flex;
                    align-items: center;
                    gap: 0.5rem;
                    font-size: 0.9rem;
                    opacity: 0.7;
                ">
                    <span>🚀</span>
                    <span>Real-time Analysis</span>
                </div>
            </div>
            
            <div style="
                margin-top: 1.5rem;
                padding-top: 1rem;
                border-top: 1px solid rgba(255, 255, 255, 0.1);
                font-size: 0.8rem;
                opacity: 0.6;
            ">
                Made with ❤️ for educators, students, and researchers worldwide
            </div>
        </div>
    </div>
    
    <style>
        @keyframes rotate {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
        }
        
        @keyframes pulse {
            0%, 100% { transform: scale(1); opacity: 0.8; }
            50% { transform: scale(1.1); opacity: 1; }
        }
    </style>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()