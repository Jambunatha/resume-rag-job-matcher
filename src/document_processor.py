from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_SIZE, CHUNK_OVERLAP, SUPPORTED_EXTENSIONS


class DocumentProcessor:
    SECTION_NAMES = {
        "Experience": ["experience", "work experience", "professional experience", "employment"],
        "Education": ["education", "academic background", "qualification"],
        "Skills": ["skills", "technical skills", "core skills", "key skills"],
        "Projects": ["projects", "personal projects", "academic projects"],
        "Certifications": ["certifications", "certification", "certificates"],
    }

    def __init__(self, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
        if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("Invalid chunk configuration.")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def validate_file(self, file_path):
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Resume not found: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix}")
        if path.stat().st_size == 0:
            raise ValueError(f"File is empty: {path}")
        return path

    def load_document(self, file_path):
        path = self.validate_file(file_path)
        try:
            if path.suffix.lower() == ".pdf":
                documents = PyPDFLoader(str(path)).load()
            else:
                docx_file = DocxDocument(str(path))
                text_parts = [
                    paragraph.text.strip()
                    for paragraph in docx_file.paragraphs
                    if paragraph.text and paragraph.text.strip()
                ]
                for table in docx_file.tables:
                    for row in table.rows:
                        row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                        if row_text:
                            text_parts.append(row_text)
                full_text = "\n".join(text_parts)
                documents = [Document(page_content=full_text, metadata={"source": str(path)})]
        except Exception as exc:
            raise RuntimeError(f"Could not extract content from {path}: {exc}") from exc

        documents = [d for d in documents if d.page_content and d.page_content.strip()]
        if not documents:
            raise ValueError(f"No usable text extracted from {path}")

        for document in documents:
            document.metadata["resume_path"] = str(path)
            document.metadata["file_type"] = path.suffix.lower()
        return documents

    def create_chunks(self, documents):
        chunks = self.text_splitter.split_documents(documents)
        if not chunks:
            raise ValueError("Chunking produced no documents.")
        for chunk in chunks:
            chunk.metadata["section"] = self.detect_section(chunk.page_content)
        return chunks

    @classmethod
    def detect_section(cls, text):
        lower_text = text.lower()
        for section, headings in cls.SECTION_NAMES.items():
            if any(heading in lower_text for heading in headings):
                return section
        return "Other"
