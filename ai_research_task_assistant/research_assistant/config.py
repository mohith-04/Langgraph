import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

def get_llm(temperature: float = 0.2):
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GOOGLE_API_KEY in the environment.")
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        temperature=temperature,
        google_api_key=key,
    )

def get_embeddings():
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GOOGLE_API_KEY in the environment.")
    return GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=key,
    )
