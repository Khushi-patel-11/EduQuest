# EduQuest: Stateful RAG-Based AI MCQ Generator 🎓

EduQuest is a privacy-first, local AI-powered web application that allows educators to upload educational PDFs and automatically generate high-quality, structured multiple-choice question (MCQ) quizzes. 

By leveraging a local **Retrieval-Augmented Generation (RAG)** pipeline, **Gemma 2 2B Instruct (via GGUF)**, and **LangGraph** orchestration, the system performs all text parsing, semantic indexing, and question generation entirely offline on standard consumer hardware.

---

## 🛠️ Technology Stack

* **Frontend:** Streamlit (Custom premium glassmorphic dark theme)
* **Backend:** FastAPI & Uvicorn (Asynchronous REST API)
* **PDF Processing:** PyMuPDF (`fitz`) & spaCy (`en_core_web_sm` NLP pipeline)
* **RAG Orchestration:** LangChain (`RecursiveCharacterTextSplitter`)
* **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
* **Vector Database:** FAISS (Local index files)
* **Orchestration Engine:** LangGraph (Stateful, looping agentic graph execution)
* **LLM Engine:** `llama-cpp-python` loading quantized **Gemma 2 2B Instruct** (`gemma-2-2b-it-Q4_K_M.gguf`)
* **Database:** MongoDB (Historical quiz tracking and persistent storage)

---

## ✨ Key Features

1. **Local & Gated-Free Inference:** Running a 4-bit quantized Gemma 2 2B model reduces RAM requirements to **~1.7 GB** (compared to 5.2GB in raw BF16), delivering **5x to 10x faster execution** on standard consumer CPUs.
2. **Stateful Agentic Generation (LangGraph):** Generation is handled by a stateful graph that validates schema correctness, deduplicates questions using string normalization, and executes automatic retries or chunk-skipping up to 3 times.
3. **Smart RAG Selection:** Supports similarity search to focus questions on user-defined topics, or uniform sampling across the entire PDF to guarantee comprehensive coverage of the document.
4. **Interactive Tester & Exporter:** Test your knowledge directly in the UI with instant feedback, track history in the MongoDB-backed dashboard, and download quizzes in **JSON** or **TXT** formats.
5. **Interactive UI Flowcharts:** Dynamically renders the complete PDF processing and RAG pipelines directly inside the Streamlit dashboard using Mermaid.js.

---

## 📁 Folder Structure

```text
mcq-generator/
│
├── backend/
│   ├── app.py                      # FastAPI API server & routing
│   ├── pdf_processor/
│   │   ├── __init__.py
│   │   └── extract_text.py         # PyMuPDF extraction and spaCy text cleaning
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── chunking.py             # Semantic Recursive text splitter
│   │   ├── embeddings.py           # Sentence Transformer embedding setup
│   │   ├── vector_store.py         # FAISS vector database builder
│   │   └── retriever.py            # Context chunks similarity/uniform retriever
│   ├── generator/
│   │   ├── __init__.py
│   │   └── mcq_generator.py        # LangGraph state machine & Gemma GGUF executor
│   ├── database/
│   │   ├── __init__.py
│   │   └── mongo.py                # MongoDB CRUD operations
│   └── models/
│       ├── __init__.py
│       └── schemas.py              # Pydantic API payload schemas
│
├── frontend/
│   └── streamlit_app.py            # Streamlit client dashboard
│
├── uploads/                        # Local storage folder for PDFs and FAISS indices
│   └── faiss/
│
├── requirements.txt                # Python project dependencies
└── README.md                       # System documentation
```

---

## 📊 System Architecture & Data Pipelines

### 1. PDF Upload & Processing Pipeline
```mermaid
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
```

### 2. RAG & MCQ Generation Pipeline (LangGraph Loop)
```mermaid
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
    ValJSON --> Deduplicate[Deduplicate Questions]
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
```

---

## 🚀 Setup & Installation

### Prerequisites
* Python 3.11+
* Local **MongoDB** server running (`mongodb://localhost:27017/`)
* C++ Compilation Tools (e.g. Visual Studio Build Tools with C++ workload on Windows, required for compiling `llama-cpp-python` upon installation)

### 1. Set Up Virtual Environment & Dependencies
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Install required packages
pip install -r requirements.txt
```

### 2. Download spaCy Model
```bash
python -m spacy download en_core_web_sm
```

### 3. Model Downloads
* The Sentence Transformers embeddings model (`all-MiniLM-L6-v2`) downloads automatically on first launch.
* The quantized Gemma GGUF model (`gemma-2-2b-it-Q4_K_M.gguf` from `bartowski` repository) will automatically download to Hugging Face's cache directory on the first quiz generation request. No manual downloads or API tokens are required.

---

## 🏃 Running the Application

### Step 1: Start the FastAPI Backend
Start the backend API server using Uvicorn:
```bash
.\venv\Scripts\python.exe -m uvicorn backend.app:app --reload --port 8000
```
*The interactive API docs will be active at [http://localhost:8000/docs](http://localhost:8000/docs).*

### Step 2: Start the Streamlit Dashboard
Open a new terminal, activate the virtual environment, and launch Streamlit:
```bash
.\venv\Scripts\streamlit run frontend/streamlit_app.py
```
*Open [http://localhost:8501](http://localhost:8501) in your browser.*
