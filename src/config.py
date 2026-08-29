from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESUME_DIRECTORY = DATA_DIR / "resumes"
JOB_DESCRIPTION_DIRECTORY = DATA_DIR / "job_descriptions"
VECTOR_STORE_PATH = BASE_DIR / "vector_store" / "faiss_index"
METADATA_PATH = BASE_DIR / "vector_store" / "resume_metadata.csv"
OUTPUT_DIRECTORY = BASE_DIR / "output"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
TOP_K = 10
