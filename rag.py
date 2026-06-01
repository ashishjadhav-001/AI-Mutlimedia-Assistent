import os
from dotenv import load_dotenv
from google import genai

# =====================================================
# LOAD ENVIRONMENT
# =====================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

client = genai.Client(
    api_key=GOOGLE_API_KEY
)

# =====================================================
# GENERATE RAG RESPONSE
# =====================================================

def generate_rag_response(
    query,
    retrieved_docs
):

    context = ""

    for doc in retrieved_docs:

        if doc["type"] == "text":

            context += f"""

TEXT CONTENT:
{doc['content']}

"""

        elif doc["type"] == "image":

            context += f"""

IMAGE DESCRIPTION:
{doc['content']}

"""

    prompt = f"""
You are an intelligent PDF assistant.

Your job is to answer ONLY from the provided context.

Rules:

1. Use only the information present in the context.

2. If the answer is present in an image description,
   use that information.

3. If the answer is present in a table,
   preserve the table values exactly.

4. If the answer cannot be found in the context,
   say:

   "The requested information is not available in the retrieved context."

5. For graphs and charts:
   - Mention the chart title.
   - Mention trends.
   - Mention comparisons.
   - Mention important observations.

6. Be precise and factual.

==================================================

CONTEXT:

{context}

==================================================

QUESTION:

{query}

==================================================

ANSWER:
"""

    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt
        )

        return response.text

    except Exception as e:

        return f"Error generating response: {str(e)}"