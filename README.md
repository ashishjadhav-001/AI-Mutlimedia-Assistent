# AI Multimedia Assistant

AI Multimedia Assistant is a Multimedia Retrieval-Augmented Generation (RAG) application that enables users to upload PDF documents and interact with their content using natural language. The system can extract text, tables, charts, graphs, and images from PDFs, create semantic embeddings, and retrieve the most relevant information in response to user queries.

Unlike traditional text-only RAG systems, this project supports multimedia retrieval by returning the original images, charts, and diagrams when relevant to the user's query.

---

## Features

* PDF text extraction
* Image extraction from PDF documents
* Multimedia retrieval using FAISS
* Semantic search with Sentence Transformers
* Gemini-powered image understanding
* Gemini-powered question answering
* Retrieval of original charts and diagrams
* Interactive Streamlit user interface
* Chat-based PDF interaction
* FAISS vector indexing

---

## Project Architecture

```text
PDF
 │
 ├── Text Extraction (PyMuPDF)
 │
 ├── Image Extraction (PyMuPDF)
 │
 ├── Gemini Vision Analysis
 │
 ├── Sentence Transformer Embeddings
 │
 ├── FAISS Vector Store
 │
 └── Gemini Response Generation
        │
        ├── Text Answer
        └── Original Image Retrieval
```

---

## Tech Stack

### Backend

* Python
* PyMuPDF (fitz)
* Sentence Transformers
* FAISS
* Google Gemini API

### Frontend

* Streamlit
* React (Optional UI)

### AI Models

* Gemini 2.5 Flash Lite
* all-MiniLM-L6-v2

---

## Project Structure

```text
AI_Multimedia_Assistant/
│
├── app.py
├── main.py
├── parser.py
├── embeddings.py
├── rag.py
│
├── extracted_images/
│
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone <repository-url>
cd AI_Multimedia_Assistant
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/Mac:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file:

```env
GOOGLE_API_KEY=your_google_api_key
```

---

## Running the Application

### Streamlit UI

```bash
streamlit run app.py
```

### Terminal Version

```bash
python main.py
```

---

## Example Queries

### Text-Based Questions

```text
What is the summary of this PDF?
```

```text
Explain the financial performance.
```

```text
What are the key findings?
```

### Multimedia Queries

```text
Show me the cumulative return chart.
```

```text
Show me the Tesla performance graph.
```

```text
Display the architecture diagram.
```

```text
Show all charts present in the document.
```

---

## Workflow

1. Upload a PDF document.
2. Extract text and images.
3. Generate image descriptions using Gemini.
4. Create embeddings using Sentence Transformers.
5. Store embeddings in FAISS.
6. Search semantically based on user query.
7. Return:

   * Relevant text answer
   * Original chart/image/diagram when applicable

---

## Future Enhancements

* OCR support for scanned PDFs
* Multi-PDF support
* Persistent chat history
* Source citation support
* Table-specific retrieval
* React + FastAPI integration
* Cloud deployment on AWS, Azure, or GCP

---

## Author

**Ashish Jadhav**

AI/ML Engineer | Generative AI | RAG Systems | MLOps
