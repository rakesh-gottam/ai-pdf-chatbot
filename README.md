# AI PDF Chatbot using FastAPI, FAISS & Groq LLM

## Overview

AI PDF Chatbot is a Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions about their content using natural language.

The application extracts text from PDFs, splits the content into chunks, generates embeddings using Sentence Transformers, stores vectors in FAISS, retrieves the most relevant content, and uses Groq-hosted Llama 3.3 70B to generate context-aware answers.

## Features

* Upload PDF documents
* Extract text from PDFs
* Document chunking using LangChain Text Splitter
* Semantic embeddings using Sentence Transformers
* Vector search using FAISS
* Retrieval-Augmented Generation (RAG)
* AI-powered question answering using Groq Llama 3.3 70B
* FastAPI REST APIs
* Interactive Swagger UI documentation

## Tech Stack

* Python
* FastAPI
* Groq API
* Llama 3.3 70B
* FAISS
* Sentence Transformers
* LangChain Text Splitters
* PyPDF
* NumPy
* Git & GitHub

## Project Architecture

PDF Upload
↓
PyPDF Text Extraction
↓
LangChain Text Splitting
↓
Sentence Transformer Embeddings
↓
FAISS Vector Database
↓
Semantic Retrieval
↓
Groq Llama 3.3 70B
↓
AI Generated Answer

## Installation

### Clone Repository

```bash
git clone https://github.com/rakesh-gottam/ai-pdf-chatbot.git
cd ai-pdf-chatbot
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a .env file:

```env
GROQ_API_KEY=your_groq_api_key
```

## Run Application

```bash
uvicorn main:app --reload
```

## API Endpoints

### Home

```http
GET /
```

### Upload PDF

```http
POST /upload-pdf/
```

### Ask Questions

```http
POST /ask/
```

Example Request:

```json
{
  "question": "What projects does Rakesh have?"
}
```

## Future Improvements

* Multi-PDF Support
* Chat History
* User Authentication
* React Frontend
* Persistent Vector Database
* Cloud Deployment

## Author

Rakesh Gottam

GitHub: https://github.com/rakesh-gottam

LinkedIn: https://linkedin.com/in/rakesh-gottam-100a28281
