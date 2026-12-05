
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

# Import retrieval functions
from retriever import keyword_search, semantic_search, hybrid_search


# Load environment variables
load_dotenv()

# Initialize FastAPI
app = FastAPI(title="CampusHelp AI")

# Initialize Groq
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")

client = Groq(api_key=GROQ_API_KEY)

MODEL = "openai/gpt-oss-120b"


# Define request format
class QueryRequest(BaseModel):
    query: str
    search_mode: str = "hybrid"


# Main API endpoint
@app.post("/ask")
def ask_question(request: QueryRequest):

    query = request.query
    search_mode = request.search_mode.lower()

    if not query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )

    if search_mode not in ["keyword", "semantic", "hybrid", "none"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid search mode."
        )

    # 1. RETRIEVAL

    sources = []

    if search_mode == "keyword":
        sources = keyword_search(query, k=3)

    elif search_mode == "semantic":
        sources = semantic_search(query, k=3)

    elif search_mode == "hybrid":
        sources = hybrid_search(query, k=3)

    elif search_mode == "none":
        sources = []

    # 2. PREPARE CONTEXT

    context = ""

    for chunk in sources:

        chunk_id = chunk.metadata["chunk_id"]

        context += f"""
        [{chunk_id}]
        {chunk.page_content}

        """

    # 3. CREATE PROMPT

    if search_mode == "none":

        prompt = f"""
        You are CampusHelp AI.

        Answer the student's question clearly.

        Question:
        {query}
        """

    else:

        prompt = f"""
        You are CampusHelp AI.

        Answer the student's question using ONLY
        the provided college handbook context.

        Rules:
        1. Do not use outside knowledge.
        2. Do not invent information.
        3. Cite the Chunk IDs used in your answer.
        4. If the answer is not available in the context,
           reply exactly:

        I could not find this information in the campus handbook.

        Context:
        {context}

        Question:
        {query}

        Answer:
        """

    # 4. GENERATE ANSWER USING GROQ

    try:

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_tokens=500
        )

        answer = response.choices[0].message.content

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Groq generation failed: {str(e)}"
        )

    # 5. RETURN ANSWER AND SOURCES

    return {
        "answer": answer,
        "sources": [
            {
                "id": chunk.metadata["chunk_id"],
                "text": chunk.page_content
            }
            for chunk in sources
        ]
    }
