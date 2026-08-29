from pathlib import Path

import pandas as pd
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from .config import EMBEDDING_MODEL, RESUME_DIRECTORY, VECTOR_STORE_PATH, METADATA_PATH
from .document_processor import DocumentProcessor
from .metadata_extractor import MetadataExtractor


class ResumeRAG:
    def __init__(self):
        self.processor = DocumentProcessor()
        self.metadata_extractor = MetadataExtractor()
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vectorstore = None

    def process_resumes(self, resume_directory=RESUME_DIRECTORY):
        directory = Path(resume_directory)
        if not directory.exists():
            raise FileNotFoundError(f"Resume directory not found: {directory}")

        chunks_all = []
        metadata_rows = []
        failures = []
        resume_files = [
            path for path in sorted(directory.iterdir())
            if path.suffix.lower() in {".pdf", ".docx"}
        ]

        print(f"Found {len(resume_files)} resume files.")
        for index, path in enumerate(resume_files, start=1):
            try:
                print(f"Processing {index}/{len(resume_files)}: {path.name}")
                docs = self.processor.load_document(path)
                full_text = "\n".join(document.page_content for document in docs)
                metadata = self.metadata_extractor.extract_metadata(full_text, path)
                chunks = self.processor.create_chunks(docs)
                for chunk in chunks:
                    chunk.metadata.update(metadata)
                chunks_all.extend(chunks)
                metadata_rows.append(metadata)
            except Exception as exc:
                print(f"FAILED: {path.name} - {exc}")
                failures.append({"resume_path": str(path), "error": str(exc)})

        print(f"Successfully processed: {len(metadata_rows)}")
        print(f"Total chunks created: {len(chunks_all)}")
        print(f"Failed files: {len(failures)}")

        if not chunks_all:
            raise ValueError("No usable PDF/DOCX resumes found. Check errors above.")
        return chunks_all, metadata_rows, failures

    def build_vector_store(self, resume_directory=RESUME_DIRECTORY):
        chunks, rows, failures = self.process_resumes(resume_directory)
        print("Creating FAISS vector store...")
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        VECTOR_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(str(VECTOR_STORE_PATH))
        pd.DataFrame(rows).to_csv(METADATA_PATH, index=False)
        return {
            "processed_resumes": len(rows),
            "chunks": len(chunks),
            "failures": failures,
        }

    def load_vector_store(self):
        if not (VECTOR_STORE_PATH / "index.faiss").exists():
            raise FileNotFoundError("FAISS index not found. Run --build-index first.")
        self.vectorstore = FAISS.load_local(
            str(VECTOR_STORE_PATH),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        return self.vectorstore

    def get_retriever(self, k=10):
        if self.vectorstore is None:
            raise RuntimeError("Vector store is not loaded.")
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )
