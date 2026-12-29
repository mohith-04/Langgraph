from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from research_assistant.config import get_embeddings

def load_pdf_documents(paths: list[str]) -> list[Document]:
    docs = []
    for path in paths:
        reader = PdfReader(path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": Path(path).name, "page": page_num, "path": str(path)}
                ))
    return docs

def build_faiss_index(paths: list[str]):
    docs = load_pdf_documents(paths)
    if not docs:
        return None
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    return FAISS.from_documents(chunks, get_embeddings())

def retrieve_documents(query: str, paths: list[str], k: int = 5) -> list[dict]:
    index = build_faiss_index(paths)
    if index is None:
        return []
    matches = index.similarity_search(query, k=k)
    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", ""),
            "page": doc.metadata.get("page", ""),
            "path": doc.metadata.get("path", ""),
        }
        for doc in matches
    ]
