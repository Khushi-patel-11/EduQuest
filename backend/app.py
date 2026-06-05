import sys
import asyncio

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from typing import List

from backend.pdf_processor.extract_text import extract_text_from_pdf, clean_text
from backend.rag.chunking import split_text_into_chunks
from backend.rag.vector_store import create_vector_store
from backend.rag.retriever import retrieve_context
from backend.generator.mcq_generator import generate_quiz
from backend.database.mongo import save_quiz, get_quiz_history, get_quiz_by_id, delete_quiz_by_id
from backend.models.schemas import GenerateMCQRequest, QuizResponse, QuizHistoryItem

app = FastAPI(
    title="RAG-Based MCQ Generator API", 
    description="Backend API for uploading PDFs, indexing in FAISS, retrieving context, and generating MCQs using FLAN-T5-base.",
    version="1.0"
)

# Enable CORS for frontend flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define file upload and vector store paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
FAISS_DIR = os.path.join(UPLOAD_DIR, "faiss")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FAISS_DIR, exist_ok=True)

@app.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Endpoint to upload a PDF file.
    It extracts the text, cleans it, chunks it, embeds it, and indexes it in FAISS.
    """
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="Invalid file type. Only PDF files (.pdf) are allowed."
        )
    
    # Save the PDF to uploads directory
    pdf_path = os.path.join(UPLOAD_DIR, file.filename)
    try:
        with open(pdf_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file: {str(e)}"
        )
        
    try:
        # 1. Extract text from PDF
        raw_text = extract_text_from_pdf(pdf_path)
        if not raw_text.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Extracted text from the PDF is empty. Please upload a readable text PDF."
            )
            
        # 2. Clean and preprocess extracted text
        cleaned_text = clean_text(raw_text)
        if not cleaned_text.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Text cleaning resulted in empty content."
            )
        
        # 3. Chunk text into semantic pieces
        docs = split_text_into_chunks(cleaned_text, metadata={"source": file.filename})
        
        # 4. Build and save local FAISS index
        faiss_path = os.path.join(FAISS_DIR, f"{file.filename}.faiss")
        create_vector_store(docs, faiss_path)
        
        return {
            "message": "PDF successfully processed, cleaned, and indexed in FAISS.",
            "filename": file.filename,
            "chunks_count": len(docs)
        }
    except HTTPException:
        # Clean up file in case of validation/HTTP exceptions
        if os.path.exists(pdf_path):
            os.remove(pdf_path)
        raise
    except Exception as e:
        # Clean up file in case of unexpected errors
        if os.path.exists(pdf_path):
            os.remove(pdf_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error occurred during PDF processing: {str(e)}"
        )

@app.post("/generate-mcq", response_model=QuizResponse)
async def generate_mcqs(request: GenerateMCQRequest):
    """
    Endpoint to retrieve relevant context chunks and generate MCQs using FLAN-T5-base.
    The generated quiz is automatically stored in MongoDB.
    """
    faiss_path = os.path.join(FAISS_DIR, f"{request.pdf_name}.faiss")
    if not os.path.exists(faiss_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Indexed FAISS database for PDF '{request.pdf_name}' not found. Please upload the PDF first."
        )
        
    try:
        # 1. Retrieve context chunks (retrieve slightly more as fallbacks)
        docs = retrieve_context(faiss_path, query=request.query, k=request.num_questions + 3)
        if not docs:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not retrieve any content chunks from the index."
            )
            
        # 2. Generate MCQs using local Gemma-2
        chunks_text = [doc.page_content for doc in docs]
        questions = generate_quiz(chunks_text)[:request.num_questions]
        
        if not questions:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to generate any MCQs. Try uploading a different PDF or checking content."
            )
            
        # 3. Save quiz to MongoDB
        quiz_title = request.quiz_title or f"Quiz on {request.pdf_name.replace('.pdf', '')}"
        quiz_id = save_quiz(quiz_title, request.pdf_name, questions)
        
        # 4. Fetch the fully saved document from MongoDB to return
        quiz_details = get_quiz_by_id(quiz_id)
        if not quiz_details:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to retrieve generated quiz from storage."
            )
            
        return quiz_details
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during MCQ generation: {str(e)}"
        )

@app.get("/history", response_model=List[QuizHistoryItem])
async def get_history():
    """
    Endpoint to retrieve the list of previously generated quizzes (excluding full questions list).
    """
    try:
        return get_quiz_history()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch quiz history: {str(e)}"
        )

@app.get("/quiz/{id}", response_model=QuizResponse)
async def get_quiz(id: str):
    """
    Endpoint to retrieve detailed questions and options for a specific quiz by its ID.
    """
    quiz = get_quiz_by_id(id)
    if not quiz:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Quiz with ID '{id}' not found."
        )
    return quiz

@app.delete("/quiz/{id}")
async def delete_quiz(id: str):
    """
    Endpoint to delete a quiz from the history by its ID.
    """
    success = delete_quiz_by_id(id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Quiz with ID '{id}' could not be deleted or does not exist."
        )
    return {"message": f"Quiz '{id}' successfully deleted."}
