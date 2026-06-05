import os
import gc
import json
import re
from llama_cpp import Llama
from typing import Dict, Any, List

_llm = None

def get_generator_model():
    """
    Loads and returns the Gemma 2 2B Instruct GGUF model.
    Caches it in memory to prevent reloading.
    """
    global _llm
    if _llm is None:
        model_name = "bartowski/gemma-2-2b-it-GGUF"
        filename = "gemma-2-2b-it-Q4_K_M.gguf"
        hf_token = os.getenv("HF_TOKEN")
        if not hf_token:
            for env_path in [".env", "backend/.env", "../.env"]:
                if os.path.exists(env_path):
                    try:
                        with open(env_path, "r") as f:
                            for line in f:
                                if line.strip().startswith("HF_TOKEN"):
                                    parts = line.split("=", 1)
                                    if len(parts) == 2:
                                        token_val = parts[1].strip().strip('"').strip("'")
                                        if token_val:
                                            hf_token = token_val
                                            break
                    except Exception:
                        pass
                if hf_token:
                    break
        
        print("Attempting to load Gemma 2 2B GGUF Model...")
        _llm = Llama.from_pretrained(
            repo_id=model_name,
            filename=filename,
            n_ctx=2048,
            token=hf_token,
            verbose=False
        )
    return _llm

def generate_mcq_from_chunk(context: str) -> Dict[str, Any]:
    """
    Generates a single MCQ from a given context chunk using Gemma 2 2B GGUF.
    """
    llm = get_generator_model()

    prompt = f"""You are an educational assessment expert. Generate a single multiple-choice question (MCQ) based strictly on the context provided.
The question must test a key concept or factual statement in the text.
Provide exactly 4 options, a correct answer (A, B, C, or D), and a clear one-sentence explanation.

Context: {context}

You MUST return ONLY a raw JSON block. Do not wrap it in markdown block tags, do not write backticks, and do not add any text before or after the JSON.
Your response must be parseable with python's json.loads.

Output format:
{{
  "question": "Clear, concise educational question",
  "options": ["Option A text", "Option B text", "Option C text", "Option D text"],
  "answer": "A",
  "explanation": "Explanation of why the answer is correct based on the context."
}}"""

    messages = [
        {"role": "user", "content": prompt},
    ]
    
    response = llm.create_chat_completion(
        messages=messages,
        temperature=0.0,
        max_tokens=256
    )
    generated_text = response["choices"][0]["message"]["content"].strip()

    # Clean potential markdown JSON block wrappers (e.g. ```json ... ```)
    cleaned_json = generated_text
    if "```" in cleaned_json:
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned_json, re.DOTALL)
        if match:
            cleaned_json = match.group(1)
        else:
            cleaned_json = cleaned_json.replace("```json", "").replace("```", "")
    
    cleaned_json = cleaned_json.strip()
    
    try:
        data = json.loads(cleaned_json)
        # Validate JSON structure
        required_keys = ["question", "options", "answer", "explanation"]
        if not all(k in data for k in required_keys):
            return {}
        if not isinstance(data["options"], list) or len(data["options"]) != 4:
            return {}
        if data["answer"] not in ["A", "B", "C", "D"]:
            return {}
        return data
    except Exception as e:
        print(f"Error parsing JSON output from Gemma: {e}")
        print(f"Raw output was: {generated_text}")
        return {}

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class QuizState(TypedDict):
    chunks: List[str]
    current_chunk_idx: int
    questions: List[Dict[str, Any]]
    seen_questions: List[str]
    attempts: int
    current_mcq: Dict[str, Any]

# Node: Generate MCQ
def generate_mcq_node(state: QuizState) -> Dict[str, Any]:
    idx = state["current_chunk_idx"]
    chunk = state["chunks"][idx]
    print(f"[LangGraph Node - Generate]: Processing chunk {idx+1}/{len(state['chunks'])}, Attempt {state['attempts']+1}")
    mcq = generate_mcq_from_chunk(chunk)
    return {"current_mcq": mcq}

# Node: Validate and Deduplicate
def validate_node(state: QuizState) -> Dict[str, Any]:
    mcq = state["current_mcq"]
    seen = list(state["seen_questions"])
    questions = list(state["questions"])
    attempts = state["attempts"]
    current_idx = state["current_chunk_idx"]

    # Basic validations
    required_keys = ["question", "options", "answer", "explanation"]
    is_valid = (
        mcq and 
        all(k in mcq for k in required_keys) and 
        isinstance(mcq["options"], list) and len(mcq["options"]) == 4 and 
        mcq["answer"] in ["A", "B", "C", "D"]
    )

    if is_valid:
        norm_q = "".join(mcq["question"].lower().split())
        if norm_q not in seen:
            seen.append(norm_q)
            questions.append({
                "question": mcq["question"],
                "options": mcq["options"],
                "correct_answer": mcq["answer"],
                "explanation": mcq["explanation"]
            })
            print(f"[LangGraph Node - Validate]: Valid question successfully created & deduplicated.")
            return {
                "questions": questions,
                "seen_questions": seen,
                "attempts": 0,
                "current_chunk_idx": current_idx + 1
            }
        else:
            print(f"[LangGraph Node - Validate]: Duplicate question detected. Skipping/Retrying.")
    else:
        print(f"[LangGraph Node - Validate]: Validation check failed for the generated MCQ.")

    return {"attempts": attempts + 1}

# Node: Skip to next chunk when retries exhausted
def skip_node(state: QuizState) -> Dict[str, Any]:
    return {
        "current_chunk_idx": state["current_chunk_idx"] + 1,
        "attempts": 0
    }

# Conditional Router Edge
def should_continue(state: QuizState) -> str:
    if state["current_chunk_idx"] >= len(state["chunks"]):
        print("[LangGraph Router]: All chunks processed. Ending quiz generation graph.")
        return END
    
    if state["attempts"] >= 3:
        print("[LangGraph Router]: Retries limit reached. Skipping this chunk.")
        return "skip"
        
    return "continue"

# Compile the Graph structure
workflow = StateGraph(QuizState)
workflow.add_node("generate", generate_mcq_node)
workflow.add_node("validate", validate_node)
workflow.add_node("skip", skip_node)

workflow.add_edge(START, "generate")
workflow.add_edge("generate", "validate")

workflow.add_conditional_edges(
    "validate",
    should_continue,
    {
        END: END,
        "continue": "generate",
        "skip": "skip"
    }
)
workflow.add_edge("skip", "generate")

quiz_graph = workflow.compile()

def generate_quiz(chunks: List[str]) -> List[Dict[str, Any]]:
    """
    Generates a list of MCQs from a list of context chunks using LangGraph pipeline.
    """
    initial_state = {
        "chunks": chunks,
        "current_chunk_idx": 0,
        "questions": [],
        "seen_questions": [],
        "attempts": 0,
        "current_mcq": {}
    }
    
    print("[LangGraph]: Starting stateful MCQ generation graph execution...")
    result = quiz_graph.invoke(initial_state)
    
    # Run GC to release RAM
    gc.collect()
    return result["questions"]
