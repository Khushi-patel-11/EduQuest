import os
from pymongo import MongoClient
from bson import ObjectId
from datetime import datetime
from typing import List, Dict, Any

# Connection string defaults to local MongoDB
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
client = MongoClient(MONGO_URI)
db = client["mcq_generator"]
quizzes_collection = db["quizzes"]

def serialize_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Helper to convert MongoDB _id (ObjectId) to string format."""
    if doc and "_id" in doc:
        doc["id"] = str(doc["_id"])
        del doc["_id"]
    return doc

def save_quiz(title: str, pdf_name: str, questions: List[Dict[str, Any]]) -> str:
    """Saves a generated quiz to MongoDB and returns its ID."""
    quiz_data = {
        "title": title,
        "pdf_name": pdf_name,
        "created_at": datetime.utcnow(),
        "questions_count": len(questions),
        "questions": questions
    }
    result = quizzes_collection.insert_one(quiz_data)
    return str(result.inserted_id)

def get_quiz_history() -> List[Dict[str, Any]]:
    """Retrieves all quiz metadata from history, sorted by creation date descending."""
    # Find all, but exclude the full 'questions' list to save bandwidth in history list
    projection = {"questions": 0}
    docs = quizzes_collection.find({}, projection).sort("created_at", -1)
    return [serialize_doc(doc) for doc in docs]

def get_quiz_by_id(quiz_id: str) -> Dict[str, Any]:
    """Retrieves a specific quiz by its ID."""
    try:
        doc = quizzes_collection.find_one({"_id": ObjectId(quiz_id)})
        return serialize_doc(doc) if doc else None
    except Exception:
        return None

def delete_quiz_by_id(quiz_id: str) -> bool:
    """Deletes a quiz by its ID. Returns True if deleted, False otherwise."""
    try:
        result = quizzes_collection.delete_one({"_id": ObjectId(quiz_id)})
        return result.deleted_count > 0
    except Exception:
        return False
