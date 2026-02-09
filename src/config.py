import os
from dotenv import load_dotenv

load_dotenv()

# If GEMINI_API_KEY is not set we run in DUMMY_MODE (offline/testing)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DUMMY_MODE = GEMINI_API_KEY is None

if not DUMMY_MODE:
	import google.generativeai as genai
	genai.configure(api_key=GEMINI_API_KEY)

GENERATION_MODEL = "models/gemini-2.5-flash"
EMBEDDING_MODEL = "models/gemini-embedding-001"
