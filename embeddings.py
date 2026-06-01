from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

import os
from dotenv import load_dotenv
from google import genai
from PIL import Image

# =====================================================
# LOAD ENVIRONMENT
# =====================================================

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# =====================================================
# IMAGE ANALYSIS USING GEMINI
# =====================================================

def describe_image(image_path):

    try:

        image = Image.open(image_path)

        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=[
                """
                Analyze this image in detail.

                If it is a chart, graph, table,
                financial figure, architecture diagram,
                workflow diagram, flowchart or figure:

                Extract:

                - Title
                - Axis labels
                - Legends
                - Categories
                - Important values
                - Trends
                - Key insights

                Return detailed text suitable
                for semantic search and RAG.
                """,
                image
            ]
        )

        return response.text

    except Exception as e:

        return f"Image analysis failed: {str(e)}"

# =====================================================
# TEXT CHUNKING
# =====================================================

def chunk_text(
    text,
    chunk_size=1500,
    overlap=200
):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(
            text[start:end]
        )

        start += chunk_size - overlap

    return chunks

# =====================================================
# PREPARE DOCUMENTS
# =====================================================

def prepare_documents(
    text,
    image_paths
):

    documents = []

    metadata = []

    # -------------------------------------------------
    # TEXT CHUNKS
    # -------------------------------------------------

    text_chunks = chunk_text(text)

    for chunk in text_chunks:

        documents.append(chunk)

        metadata.append({
            "type": "text",
            "content": chunk
        })

    # -------------------------------------------------
    # IMAGE ANALYSIS
    # -------------------------------------------------

    for image_path in image_paths:

        print(
            f"Analyzing image: {image_path}"
        )

        image_description = describe_image(
            image_path
        )

        documents.append(
            image_description
        )

        metadata.append({
            "type": "image",
            "image_path": image_path,
            "content": image_description
        })

    return documents, metadata

# =====================================================
# CREATE EMBEDDINGS
# =====================================================

def create_embeddings(
    documents
):

    embeddings = model.encode(
        documents,
        convert_to_numpy=True
    )

    return embeddings

# =====================================================
# BUILD FAISS INDEX
# =====================================================

def build_faiss_index(
    embeddings
):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(
        embeddings.astype(
            np.float32
        )
    )

    return index

# =====================================================
# SEARCH DOCUMENTS
# =====================================================

def search_documents(
    query,
    index,
    metadata,
    top_k=5
):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = query_embedding.astype(
        np.float32
    )

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for idx in indices[0]:

        if idx < len(metadata):

            results.append(
                metadata[idx]
            )

    return results