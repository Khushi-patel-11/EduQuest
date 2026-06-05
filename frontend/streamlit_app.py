import sys
import asyncio

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


import streamlit as st
import requests
import json
import os
from datetime import datetime

# Set page configuration with a modern look
st.set_page_config(
    page_title="AI-Powered MCQ Generator",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API endpoint configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Inject Custom CSS for Premium Design
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Overall Background */
    .stApp {
        background: linear-gradient(135deg, #090d16 0%, #111827 50%, #1e1b4b 100%);
        color: #f1f5f9;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #070a13;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Header card */
    .header-container {
        background: linear-gradient(90deg, rgba(99, 102, 241, 0.15) 0%, rgba(139, 92, 246, 0.15) 100%);
        padding: 30px;
        border-radius: 20px;
        border: 1px solid rgba(139, 92, 246, 0.3);
        margin-bottom: 30px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    
    /* Premium Glassmorphic cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        border: 1px rgba(255, 255, 255, 0.06) solid;
        padding: 24px;
        margin-bottom: 20px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .glass-card:hover {
        border-color: rgba(139, 92, 246, 0.3);
        transform: translateY(-2px);
    }
    
    /* Glow text */
    .glow-text {
        background: linear-gradient(90deg, #a78bfa 0%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    
    /* Subtitle */
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-top: 5px;
    }
    
    /* MCQ Elements styling */
    .question-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #f8fafc;
        margin-bottom: 12px;
    }
    
    .explanation-box {
        background: rgba(99, 102, 241, 0.1);
        border-left: 4px solid #8b5cf6;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin-top: 15px;
        font-size: 0.95rem;
    }
    
    .score-container {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 700;
        color: white;
        margin-bottom: 20px;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);
    }
    
    /* Button Customization */
    div.stButton > button {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.3);
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.5);
        background: linear-gradient(90deg, #4f46e5 0%, #7c3aed 100%);
        color: white;
    }
    
    /* File uploader hover styling */
    div[data-testid="stFileUploader"] {
        border: 2px dashed rgba(139, 92, 246, 0.2);
        padding: 20px;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.01);
    }
</style>
""", unsafe_allow_html=True)

# Helper function to query backend health check
def check_backend_connection():
    try:
        # FastAPI might not expose a root endpoint, but we can verify it answers HTTP
        response = requests.get(f"{API_URL}/history", timeout=3)
        return response.status_code == 200
    except Exception:
        return False

# Initialize session state variables
if "current_quiz" not in st.session_state:
    st.session_state.current_quiz = None
if "selected_answers" not in st.session_state:
    st.session_state.selected_answers = {}
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

# Title Banner
st.markdown("""
<div class="header-container">
    <h1 style="margin: 0;"><span class="glow-text">AI MCQ Generator</span> 🎓</h1>
    <div class="subtitle">Extract content from educational PDFs and generate multiple-choice quizzes using RAG & Gemma-2</div>
</div>
""", unsafe_allow_html=True)

# Connection Alert
backend_online = check_backend_connection()
if not backend_online:
    st.warning("⚠️ FastAPI Backend is offline. Please make sure the backend server is running on port 8000.")

# Navigation Sidebar
with st.sidebar:
    st.markdown("### 🧭 Navigation")
    menu = st.radio("Go to:", ["Create Quiz", "Quiz History", "System Architecture"], index=0)
    
    st.markdown("---")
    st.markdown("### ⚙️ System Details")
    st.info(
        "**LLM:** Gemma-2-2b-it\n\n"
        "**Embeddings:** all-MiniLM-L6-v2\n\n"
        "**Vector Store:** FAISS\n\n"
        "**Database:** MongoDB\n\n"
        "**RAG Context:** Top chunks retrieved via similarity search or uniform sampling."
    )

if menu == "Create Quiz":
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("📁 Upload Materials")
        uploaded_file = st.file_uploader("Upload educational PDF", type=["pdf"])
        
        st.markdown("### 🛠️ Configuration")
        num_questions = st.slider("Number of Questions", min_value=5, max_value=15, value=10)
        
        quiz_title = st.text_input("Quiz Title (Optional)", placeholder="e.g. Chapter 1: Photosynthesis")
        query_focus = st.text_input("RAG Focus / Topics (Optional)", placeholder="e.g. chloroplasts, light reaction")
        
        generate_btn = st.button("Generate Quiz ⚡", disabled=not backend_online or uploaded_file is None)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Handle file upload & processing
        if uploaded_file is not None and backend_online:
            # Check if we've already uploaded/processed this file
            if uploaded_file.name not in st.session_state.uploaded_files:
                with st.spinner("Uploading and indexing PDF in RAG..."):
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    try:
                        res = requests.post(f"{API_URL}/upload", files=files, timeout=60)
                        if res.status_code in [200, 201]:
                            st.success(f"✅ Loaded: {uploaded_file.name}")
                            st.session_state.uploaded_files.append(uploaded_file.name)
                        else:
                            st.error(f"Error indexing: {res.json().get('detail', 'Unknown error')}")
                    except Exception as e:
                        st.error(f"Failed to connect to backend: {e}")
                        
        if generate_btn and uploaded_file:
            with st.spinner("Generating MCQs using local Gemma 2 2B Instruct... This may take a few minutes on CPU."):
                payload = {
                    "pdf_name": uploaded_file.name,
                    "quiz_title": quiz_title if quiz_title.strip() else None,
                    "query": query_focus if query_focus.strip() else None,
                    "num_questions": num_questions
                }
                try:
                    res = requests.post(f"{API_URL}/generate-mcq", json=payload, timeout=600)
                    if res.status_code == 200:
                        st.session_state.current_quiz = res.json()
                        st.session_state.selected_answers = {}
                        st.session_state.quiz_submitted = False
                        st.success("🎉 Quiz generated successfully!")
                    else:
                        st.error(f"Generation error: {res.json().get('detail', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Error calling generator API: {e}")

    with col2:
        if st.session_state.current_quiz:
            quiz = st.session_state.current_quiz
            
            st.markdown(f"<h2>{quiz['title']}</h2>", unsafe_allow_html=True)
            st.markdown(f"<p style='color: #64748b;'>Source PDF: <b>{quiz['pdf_name']}</b> | Created: {datetime.strptime(quiz['created_at'], '%Y-%m-%dT%H:%M:%S.%f').strftime('%b %d, %Y - %H:%M') if '.' in quiz['created_at'] else quiz['created_at']}</p>", unsafe_allow_html=True)
            
            # Interactive Quiz Form
            st.write("---")
            
            for idx, q in enumerate(quiz["questions"]):
                st.markdown(f"<div class='glass-card'>", unsafe_allow_html=True)
                st.markdown(f"<div class='question-title'>Q{idx+1}. {q['question']}</div>", unsafe_allow_html=True)
                
                # Get selected answer
                ans_key = f"q_{idx}"
                options = q["options"]
                
                # Map letters A, B, C, D to indices
                option_letters = ["A", "B", "C", "D"]
                
                # Select box or radio buttons
                choice = st.radio(
                    "Choose option:",
                    options,
                    index=None,
                    key=ans_key,
                    disabled=st.session_state.quiz_submitted,
                    label_visibility="collapsed"
                )
                
                # If quiz was submitted, show correctness
                if st.session_state.quiz_submitted:
                    correct_letter = q["correct_answer"].strip().upper()
                    
                    # Find correct option content
                    correct_index = option_letters.index(correct_letter) if correct_letter in option_letters else 0
                    correct_option_content = options[correct_index] if correct_index < len(options) else ""
                    
                    selected_val = st.session_state.selected_answers.get(ans_key)
                    
                    # Determine coloring
                    for opt_letter, opt_content in zip(option_letters, options):
                        if opt_content == correct_option_content:
                            st.markdown(f"<div style='color: #10b981; font-weight: bold;'>✔️ {opt_letter}) {opt_content} (Correct)</div>", unsafe_allow_html=True)
                        elif selected_val == opt_content:
                            st.markdown(f"<div style='color: #ef4444; font-weight: bold;'>❌ {opt_letter}) {opt_content} (Your Choice)</div>", unsafe_allow_html=True)
                        else:
                            st.markdown(f"<div style='color: #64748b;'>{opt_letter}) {opt_content}</div>", unsafe_allow_html=True)
                    
                    # Show explanation
                    st.markdown(f"<div class='explanation-box'><b>Explanation:</b> {q['explanation']}</div>", unsafe_allow_html=True)
                
                st.markdown("</div>", unsafe_allow_html=True)
                
            # Submission section
            if not st.session_state.quiz_submitted:
                submit_btn = st.button("Submit Answers 📝")
                if submit_btn:
                    # Save answers in state
                    for i in range(len(quiz["questions"])):
                        st.session_state.selected_answers[f"q_{i}"] = st.session_state[f"q_{i}"]
                    st.session_state.quiz_submitted = True
                    st.rerun()
            else:
                # Calculate score
                correct_count = 0
                option_letters = ["A", "B", "C", "D"]
                for idx, q in enumerate(quiz["questions"]):
                    correct_letter = q["correct_answer"].strip().upper()
                    correct_index = option_letters.index(correct_letter) if correct_letter in option_letters else 0
                    correct_option_content = q["options"][correct_index] if correct_index < len(q["options"]) else ""
                    
                    selected_val = st.session_state.selected_answers.get(f"q_{idx}")
                    if selected_val == correct_option_content:
                        correct_count += 1
                
                pct = int((correct_count / len(quiz["questions"])) * 100)
                st.markdown(f"""
                <div class="score-container">
                    Your Score: {correct_count} / {len(quiz["questions"])} ({pct}%)
                </div>
                """, unsafe_allow_html=True)
                
                if st.button("Retake Quiz 🔄"):
                    st.session_state.quiz_submitted = False
                    st.session_state.selected_answers = {}
                    st.rerun()
                    
            # Export Options
            st.markdown("### 📥 Export Quiz")
            export_col1, export_col2 = st.columns(2)
            
            # JSON format
            json_str = json.dumps(quiz, indent=4)
            export_col1.download_button(
                label="Download JSON 📂",
                data=json_str,
                file_name=f"{quiz['title'].lower().replace(' ', '_')}_quiz.json",
                mime="application/json"
            )
            
            # Text format
            txt_content = f"QUIZ: {quiz['title']}\nSource: {quiz['pdf_name']}\nCreated: {quiz['created_at']}\n\n"
            for i, q in enumerate(quiz["questions"]):
                txt_content += f"Q{i+1}. {q['question']}\n"
                for letter, opt in zip(["A", "B", "C", "D"], q["options"]):
                    txt_content += f"  {letter}) {opt}\n"
                txt_content += f"Correct Answer: {q['correct_answer']}\n"
                txt_content += f"Explanation: {q['explanation']}\n\n"
                txt_content += "-"*40 + "\n\n"
                
            export_col2.download_button(
                label="Download Text 📄",
                data=txt_content,
                file_name=f"{quiz['title'].lower().replace(' ', '_')}_quiz.txt",
                mime="text/plain"
            )
        else:
            st.info("👈 Upload a PDF file and customize the options in the sidebar to generate a new MCQ quiz.")

elif menu == "Quiz History":
    st.subheader("📚 Saved Quizzes & History")
    
    if not backend_online:
        st.error("Cannot load history because FastAPI backend is offline.")
    else:
        try:
            res = requests.get(f"{API_URL}/history")
            if res.status_code == 200:
                history = res.json()
                
                if not history:
                    st.info("No generated quizzes found in history yet. Go to 'Create Quiz' to generate one!")
                else:
                    search_query = st.text_input("🔍 Search History", placeholder="Search by quiz title or PDF name...")
                    
                    # Filter history if query
                    filtered_history = history
                    if search_query:
                        filtered_history = [
                            q for q in history 
                            if search_query.lower() in q["title"].lower() or search_query.lower() in q["pdf_name"].lower()
                        ]
                    
                    # Display history cards
                    for item in filtered_history:
                        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                        col1, col2, col3 = st.columns([3, 1, 1])
                        
                        created_dt = item["created_at"]
                        try:
                            # Parse standard UTC ISO format
                            if "." in created_dt:
                                created_dt = datetime.strptime(created_dt, '%Y-%m-%dT%H:%M:%S.%f').strftime('%b %d, %Y - %H:%M')
                            else:
                                created_dt = datetime.strptime(created_dt, '%Y-%m-%dT%H:%M:%S').strftime('%b %d, %Y - %H:%M')
                        except Exception:
                            pass
                            
                        with col1:
                            st.markdown(f"<h3 style='margin: 0;'>{item['title']}</h3>", unsafe_allow_html=True)
                            st.markdown(f"<span style='color: #64748b;'>PDF: <b>{item['pdf_name']}</b> | {item['questions_count']} questions | Created: {created_dt}</span>", unsafe_allow_html=True)
                            
                        with col2:
                            # Load Quiz button
                            if st.button("Take Quiz 📝", key=f"load_{item['id']}"):
                                try:
                                    detail_res = requests.get(f"{API_URL}/quiz/{item['id']}")
                                    if detail_res.status_code == 200:
                                        st.session_state.current_quiz = detail_res.json()
                                        st.session_state.selected_answers = {}
                                        st.session_state.quiz_submitted = False
                                        st.success(f"Quiz '{item['title']}' loaded! Go to the 'Create Quiz' tab to view and complete it.")
                                    else:
                                        st.error("Failed to load quiz details.")
                                except Exception as e:
                                    st.error(f"Error: {e}")
                                    
                        with col3:
                            # Delete Quiz button
                            if st.button("Delete 🗑️", key=f"del_{item['id']}"):
                                try:
                                    del_res = requests.delete(f"{API_URL}/quiz/{item['id']}")
                                    if del_res.status_code == 200:
                                        st.success(f"Deleted quiz successfully!")
                                        st.rerun()
                                    else:
                                        st.error(f"Delete failed: {del_res.json().get('detail', 'Unknown error')}")
                                except Exception as e:
                                    st.error(f"Error: {e}")
                                    
                        st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.error("Failed to retrieve quiz history from API backend.")
        except Exception as e:
            st.error(f"Failed to fetch history: {e}")

elif menu == "System Architecture":
    st.subheader("📊 System Architecture & Data Pipelines")
    st.markdown("Explore the workflows of our RAG-based AI MCQ Generator.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<div class='glass-card' style='height: 100%;'>", unsafe_allow_html=True)
        st.markdown("### 📁 1. PDF Upload & Processing Pipeline")
        st.markdown("This flowchart shows how uploaded educational PDFs are validated, parsed, cleaned using **spaCy**, split into semantic chunks, embedded using **all-MiniLM-L6-v2**, and stored in local **FAISS** index files.")
        
        pdf_pipeline_mermaid = """
        graph TD
            StartUpload([Start: Upload PDF]) --> ValPDF[Validate PDF]
            ValPDF --> SaveTemp[Save Temp File]
            SaveTemp --> Extract[Extract Text]
            Extract --> Clean[Clean Text]
            Clean --> TextValid{Text valid?}
            TextValid -- No --> FailClean[Fail + Cleanup]
            TextValid -- Yes --> Chunk[Chunk Text]
            Chunk --> Embed[Embed Chunks]
            Embed --> BuildFAISS[Build FAISS Index]
            BuildFAISS --> SaveFAISS[Save FAISS to Disk]
            SaveFAISS --> ReturnSuccess([Return Success])

            style StartUpload fill:#1e1b4b,stroke:#6366f1,stroke-width:2px,color:#fff
            style ReturnSuccess fill:#1e1b4b,stroke:#6366f1,stroke-width:2px,color:#fff
            style TextValid fill:#312e81,stroke:#8b5cf6,stroke-width:2px,color:#fff
            style FailClean fill:#991b1b,stroke:#f87171,stroke-width:2px,color:#fff
        """
        st.components.v1.html(f"""
        <div style="background: #090d16; padding: 20px; border-radius: 10px; border: 1px solid rgba(255,255,255,0.05); overflow: auto;">
            <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
            <script>mermaid.initialize({{startOnLoad:true, theme:'dark'}});</script>
            <div class="mermaid" style="display: flex; justify-content: center;">
                {pdf_pipeline_mermaid}
            </div>
        </div>
        """, height=650, scrolling=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='glass-card' style='height: 100%;'>", unsafe_allow_html=True)
        st.markdown("### ⚡ 2. RAG & MCQ Generation Pipeline")
        st.markdown("This flowchart illustrates the retrieval phase, structured prompt generation, local inference via **Gemma 2 2B Instruct GGUF**, output validation/deduplication, and persistent storage in **MongoDB**.")
        
        rag_pipeline_mermaid = """
        graph TD
            Start([Start: Generate Quiz]) --> ValReq[Validate Request]
            ValReq --> FAISSExist{FAISS exists?}
            FAISSExist -- No --> FailMissing[Fail: Index Missing]
            FAISSExist -- Yes --> LoadFAISS[Load FAISS]
            LoadFAISS --> RetrieveChunks[Retrieve Context Chunks]
            RetrieveChunks --> ChunksFound{Chunks found?}
            ChunksFound -- No --> FailNoContext[Fail: No Context]
            ChunksFound -- Yes --> PrepChunks[Prepare Chunks for Generation]
            PrepChunks --> GenMCQ[Generate MCQ per Chunk]
            GenMCQ --> ValJSON[Validate JSON Output]
            GenMCQ --> Deduplicate[Deduplicate Questions]
            Deduplicate --> EnoughQS{Enough Questions?}
            EnoughQS -- No --> Regen[Regenerate Missing]
            Regen --> GenMCQ
            EnoughQS -- Yes --> SaveMongo[Save Quiz to MongoDB]
            SaveMongo --> FetchQuiz[Fetch Saved Quiz]
            FetchQuiz --> ReturnQuiz([Return Quiz])

            style Start fill:#1e1b4b,stroke:#6366f1,stroke-width:2px,color:#fff
            style ReturnQuiz fill:#1e1b4b,stroke:#6366f1,stroke-width:2px,color:#fff
            style FAISSExist fill:#312e81,stroke:#8b5cf6,stroke-width:2px,color:#fff
            style ChunksFound fill:#312e81,stroke:#8b5cf6,stroke-width:2px,color:#fff
            style EnoughQS fill:#312e81,stroke:#8b5cf6,stroke-width:2px,color:#fff
            style FailMissing fill:#991b1b,stroke:#f87171,stroke-width:2px,color:#fff
            style FailNoContext fill:#991b1b,stroke:#f87171,stroke-width:2px,color:#fff
        """
        st.components.v1.html(f"""
        <div style="background: #090d16; padding: 20px; border-radius: 10px; border: 1px solid rgba(255,255,255,0.05); overflow: auto;">
            <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
            <script>mermaid.initialize({{startOnLoad:true, theme:'dark'}});</script>
            <div class="mermaid" style="display: flex; justify-content: center;">
                {rag_pipeline_mermaid}
            </div>
        </div>
        """, height=650, scrolling=True)
        st.markdown("</div>", unsafe_allow_html=True)
