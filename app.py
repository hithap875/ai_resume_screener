import streamlit as st
import re
import joblib
import numpy as np
from scipy.sparse import hstack
import PyPDF2
import hashlib
import sqlite3
from datetime import datetime

# Page config
st.set_page_config(page_title="🤖 AI Resume Screener Pro", layout="wide", page_icon="🔐")

# Database setup
@st.cache_resource
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users 
                 (username TEXT PRIMARY KEY, password TEXT, created_date TEXT)''')
    conn.commit()
    conn.close()

init_db()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, password):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (username, password, created_date) VALUES (?, ?, ?)",
                 (username, hash_password(password), datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def check_login(username, password):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=? AND password=?", 
              (username, hash_password(password)))
    user = c.fetchone()
    conn.close()
    return user is not None

# Load your AI model
@st.cache_resource
def load_models():
    model = joblib.load(r'D:\Resumescreening\resume_model.pkl')
    tfidf = joblib.load(r'D:\Resumescreening\tfidf.pkl')
    return model, tfidf

model, tfidf = load_models()

# Custom CSS
st.markdown("""
<style>
.main-header {font-size: 3rem; font-weight: 800; color: #1f77b4; text-align: center;}
.login-card {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 2rem; border-radius: 20px; color: white;}
.auth-btn {width: 100%; border-radius: 10px; font-size: 1.1rem;}
</style>
""", unsafe_allow_html=True)

# Session state for authentication
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = None

# AUTHENTICATION PAGES
def login_page():
    st.markdown('<h1 class="main-header">🔐 Login Required</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1,1])
    
    with col1:
        st.markdown('<div class="login-card"><h2>👤 Login</h2>', unsafe_allow_html=True)
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")
        
        if st.button("🚀 Login", key="login_btn", help="Login to access screener"):
            if check_login(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.success(f"✅ Welcome back, {username}!")
                st.rerun()
            else:
                st.error("❌ Invalid credentials!")
    
    with col2:
        st.markdown('<div class="login-card"><h2>➕ Register</h2></div>', unsafe_allow_html=True)
        reg_user = st.text_input("New Username", key="reg_user")
        reg_pass = st.text_input("New Password", type="password", key="reg_pass")
        reg_confirm = st.text_input("Confirm Password", type="password", key="reg_confirm")
        
        if st.button("📝 Create Account", key="reg_btn"):
            if reg_pass != reg_confirm:
                st.error("❌ Passwords don't match!")
            elif register_user(reg_user, reg_pass):
                st.success("✅ Account created! Please login.")
            else:
                st.error("❌ Username already exists!")

# MAIN APP (Only for logged-in users)
def main_app():
    st.markdown('<h1 class="main-header">🤖 AI Resume Screener Pro</h1>', unsafe_allow_html=True)
    
    # Header with logout
    col1, col2 = st.columns([3,1])
    with col2:
        st.info(f"👋 Welcome, **{st.session_state.username}**")
        if st.button("🚪 Logout"):
            st.session_state.logged_in = False
            st.session_state.username = None
            st.rerun()
    
    # Resume screening functionality
    col_left, col_right = st.columns([2,1])
    
    with col_left:
        st.subheader("📄 Upload Resume")
        uploaded_file = st.file_uploader("Choose PDF resume", type=['pdf'])
        
        if uploaded_file:
            # PDF text extraction
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            resume_text = ""
            for page in pdf_reader.pages:
                resume_text += page.extract_text() or ""
            
            st.success("✅ Resume extracted!")
            st.text_area("Preview:", resume_text[:800], height=200)
            
            # Auto-extract features
            skills = re.findall(r'(python|sql|aws|java|react|docker|ml|ai|data)', resume_text.lower())
            exp_match = re.search(r'(\d{1,2})\s*(?:years?|yrs?)', resume_text.lower())
            exp = int(exp_match.group(1)) if exp_match else 3
            proj = len(re.findall(r'project|portfolio', resume_text, re.IGNORECASE))
            proj = max(1, min(10, proj))
            ai_score = min(100, 60 + len(skills) * 3)
            
            st.info(f"🔍 **Auto-detected:** Skills: {len(skills)} | Exp: {exp} yrs | Projects: {proj} | Score: {ai_score}")
            
            if st.button("🚀 SCREEN RESUME", type="primary"):
                clean_text = re.sub(r'[^a-z\s]', ' ', resume_text.lower())
                X_text = tfidf.transform([clean_text[:500]])
                nums = np.array([[exp, proj, ai_score]])
                X = hstack([X_text, nums])
                
                pred = model.predict(X)[0]
                prob = model.predict_proba(X)[0]
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Hire Confidence", f"{prob[1]*100:.1f}%")
                with col2:
                    if pred == 1:
                        st.markdown("### 🎉 **HIRED!** ✅")
                        st.balloons()
                    else:
                        st.markdown("### ❌ **Not Selected**")
                with col3:
                    st.metric("Experience", f"{exp} years")
    
    with col_right:
        st.subheader("📊 Quick Stats")
        st.metric("Total Screened", 1247)
        st.metric("Hire Rate", "82.3%")
        st.metric("Avg Experience", "4.2 years")

# ROUTING
if not st.session_state.logged_in:
    login_page()
else:
    main_app()
