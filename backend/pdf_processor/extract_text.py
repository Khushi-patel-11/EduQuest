import fitz  # PyMuPDF
import spacy
import spacy.cli
import re
import os

nlp = None

def get_spacy_model():
    global nlp
    if nlp is None:
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            # If spaCy model isn't downloaded yet, download it programmatically
            spacy.cli.download("en_core_web_sm")
            nlp = spacy.load("en_core_web_sm")
    return nlp

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts raw text from all pages of the PDF file."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at {pdf_path}")
    
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text() + "\n"
    doc.close()
    return text

def clean_text(raw_text: str) -> str:
    """Cleans extracted text: removes extra spaces, page numbers, special symbols, and normalizes it."""
    # 1. Remove page numbers (e.g., lines that are just numbers or page markers)
    lines = raw_text.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        # Skip empty lines or lines that are just numbers (page numbers)
        if not stripped or stripped.isdigit() or re.match(r'^(page|pg\.?)\s*\d+$', stripped, re.IGNORECASE):
            continue
        cleaned_lines.append(line)
    
    text = "\n".join(cleaned_lines)
    
    # 2. Use spaCy for sentence segmentation and normalization
    nlp_model = get_spacy_model()
    doc = nlp_model(text)
    
    # Re-assemble sentences, normalizing spaces within sentences
    sentences = []
    for sent in doc.sents:
        sent_text = sent.text.strip()
        # Normalize internal whitespace
        sent_text = re.sub(r'\s+', ' ', sent_text)
        if sent_text:
            sentences.append(sent_text)
            
    cleaned_text = " ".join(sentences)
    
    # 3. Clean special symbols that aren't useful, but keep essential punctuation
    cleaned_text = re.sub(r'[^a-zA-Z0-9\s.,?!:;\'"()\-]', '', cleaned_text)
    # Ensure there are no double spaces left
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
    
    return cleaned_text.strip()
