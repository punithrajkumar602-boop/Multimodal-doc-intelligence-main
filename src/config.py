"""
Central configuration for the Multi-Modal Document Intelligence pipeline.
"""
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = "llama-3.1-8b-instant"

# Vision-capable model for chart/image Q&A. Groq's llama-3.2-vision models
# handle image understanding; swap here if using a different provider.
VISION_MODEL = "llama-3.2-11b-vision-preview"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4

# Minimum extracted text length per page before it's treated as a
# "scanned" page requiring OCR rather than a native text page
MIN_TEXT_LENGTH_FOR_NATIVE_PAGE = 20

if not GROQ_API_KEY:
    print("[WARNING] GROQ_API_KEY not set. Add it to your .env file before running.")
