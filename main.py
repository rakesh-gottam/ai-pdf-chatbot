from openai import OpenAI
from dotenv import load_dotenv
import os
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from pydantic import BaseModel
import io

# Load Environment Variables
load_dotenv(".env")

# FastAPI App
app = FastAPI()

# Groq Client
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# Embedding Model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Global Variables
vector_store = None
stored_chunks = []

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "AI PDF Chatbot Running Successfully"
    }


@app.post("/upload-pdf/")
async def upload_pdf(file: UploadFile = File(...)):

    global vector_store, stored_chunks

    contents = await file.read()

    pdf = PdfReader(io.BytesIO(contents))

    extracted_text = ""

    for page in pdf.pages:
        text = page.extract_text()

        if text:
            extracted_text += text + "\n"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(extracted_text)

    embeddings = embedding_model.encode(chunks)

    dimension = embeddings.shape[1]

    vector_store = faiss.IndexFlatL2(dimension)

    vector_store.add(
        np.array(embeddings, dtype=np.float32)
    )

    stored_chunks = chunks

    return {
        "filename": file.filename,
        "total_chunks": len(chunks),
        "vector_dimension": dimension,
        "vectors_stored": vector_store.ntotal
    }


class QuestionRequest(BaseModel):
    question: str


@app.post("/ask/")
async def ask_question(request: QuestionRequest):

    global vector_store, stored_chunks

    if vector_store is None:
        return {
            "error": "Please upload a PDF first."
        }

    query_embedding = embedding_model.encode(
        [request.question]
    )

    distances, indices = vector_store.search(
        np.array(query_embedding, dtype=np.float32),
        k=3
    )

    relevant_chunks = []

    for idx in indices[0]:
        relevant_chunks.append(
            stored_chunks[idx]
        )

    context = "\n\n".join(relevant_chunks)

    prompt = f"""
Answer the question using ONLY the provided context.

Context:
{context}

Question:
{request.question}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return {
        "question": request.question,
        "answer": response.choices[0].message.content
    }