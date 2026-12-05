# vectorForge_learningPhase_RAG
RAG based task of vector forge learning phase.
video link:https://drive.google.com/file/d/1MjSeM3uQFA_G5a3OiwR4LmA1N0el9uIg/view?usp=drive_link
# Retriever.py

## About

This file contains the retrieval part of my CampusHelp AI project. The main purpose of this file is to load the college handbook, split it into smaller chunks, store the embeddings in ChromaDB and retrieve relevant information whenever a user asks a question.

I have implemented three different search methods: Keyword Search, Semantic Search and Hybrid Search.

## 1. Document Loading

First, I load the cleaned `campus_handbook.txt` file using LangChain's TextLoader.

This file contains the college rules and regulations that will be used as the knowledge source for my RAG application.

## 2. Text Splitting

After loading the document, I split it into smaller chunks using `RecursiveCharacterTextSplitter`.

The following settings are used:

- Chunk size: 500 characters
- Chunk overlap: 50 characters

I also assign a unique ID to every chunk, such as `chunk_0`, `chunk_1`, etc.

## 3. Embedding and Storing

For generating embeddings, I use the Hugging Face model:

`sentence-transformers/all-MiniLM-L6-v2`

The model converts each text chunk into numerical vectors.

I store these vectors along with their corresponding text chunks in ChromaDB. This allows me to perform semantic searches later.

## 4. Search Methods

### Keyword Search

For keyword search, I use the BM25 algorithm with the `rank_bm25` library.

It searches for matching words between the user's query and the document chunks and returns the top 3 relevant chunks.

### Semantic Search

For semantic search, I use ChromaDB along with the Hugging Face embedding model.

Instead of only matching exact words, it finds chunks based on the meaning of the user's query.

### Hybrid Search

Hybrid search combines the results of Keyword Search and Semantic Search.

I use Reciprocal Rank Fusion (RRF) to combine both result lists. It calculates a score based on the ranking of each chunk in the two search methods.

Chunks that rank well in both methods get a higher combined score.

The RRF constant used is 60.

## 5. Libraries Used

- `langchain-community` – For loading documents.
- `langchain-text-splitters` – For splitting documents into chunks.
- `langchain-huggingface` – For generating embeddings.
- `langchain-chroma` – For connecting LangChain with ChromaDB.
- `chromadb` – For storing embeddings.
- `sentence-transformers` – For the embedding model.
- `rank-bm25` – For keyword search.

## 6. How to Run

First, install the required libraries:

```bash
pip install -r requirements.txt
```

Then run the file:

```bash
python retriever.py
```

After running it, enter a question to test the three retrieval methods.

## 7. Output

The program displays the top 3 retrieved chunks for each search method:

1. Keyword Search
2. Semantic Search
3. Hybrid Search

These retrieved chunks are later used by the backend to provide context to the LLM while generating answers.

--- 
**File:** retriever.py

# Backend (`backend.py`)

## Overview
This file contains the backend of the CampusHelp AI project. It is built using FastAPI and connects the retrieval system with the Groq LLM to answer questions based on the campus handbook.

## Features
- Supports four search modes: Keyword, Semantic, Hybrid, and No RAG.
- Uses Groq API with the `openai/gpt-oss-120b` model to generate answers.
- Retrieves the top 3 relevant chunks for Keyword, Semantic, and Hybrid search.
- Uses the retrieved chunks as context for generating answers.
- Returns the generated answer along with the retrieved sources.
- Checks for empty queries and invalid search modes.

## Technologies Used
- Python
- FastAPI
- Groq API
- Pydantic
- Python-dotenv

## API Endpoint

### POST `/ask`

This endpoint takes a question and a search mode as input.

**Example request:**

```json
{
    "query": "What is the minimum attendance requirement?",
    "search_mode": "hybrid"
}
```

**Available search modes:**

| Mode | Description |
|---|---|
| `keyword` | Uses BM25 for keyword-based search. |
| `semantic` | Uses embeddings to find similar chunks. |
| `hybrid` | Combines keyword and semantic search. |
| `none` | Generates an answer without using RAG. |

## How It Works
1. Loads the Groq API key from the `.env` file.
2. Receives the question and selected search mode from the frontend.
3. Calls the corresponding retrieval function from `retriever.py`.
4. Retrieves the top 3 relevant chunks (except in No RAG mode).
5. Passes the retrieved context and question to the LLM.
6. Generates an answer using the Groq API.
7. Returns the answer and retrieved sources to the frontend.

## Setup and Execution

1. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

2. Create a `.env` file and add your Groq API key:

   ```env
   GROQ_API_KEY=your_api_key
   ```

3. Run the backend:

   ```bash
   uvicorn backend:app --reload
   ```

4. Open the API documentation in your browser:

   ```text
   http://127.0.0.1:8000/docs
   ```

## Note
In No RAG mode, the LLM answers directly without using the campus handbook. In the other three modes, it is instructed to answer only using the retrieved handbook context.

# Streamlit Frontend (`app.py`)

## Overview
`app.py` implements the user interface for the CampusHelp AI application using **Streamlit**. It allows users to interact with the RAG-based question-answering system through a simple web interface.

Users can select a retrieval method, enter a question, view the generated answer, and inspect the retrieved document chunks used to generate the response.

## Features

- **Multiple Retrieval Modes:** Supports four modes:
  - **No RAG:** Generates an answer without retrieving information from the campus handbook.
  - **Keyword Search:** Retrieves relevant document chunks using BM25 keyword-based retrieval.
  - **Semantic Search:** Retrieves contextually relevant chunks using vector similarity search with embeddings.
  - **Hybrid Search:** Combines keyword and semantic retrieval using Reciprocal Rank Fusion (RRF).

- **Question Input:** Provides a text input area where users can enter their questions.

- **Answer Generation:** Displays the response generated by the backend based on the selected retrieval method.

- **Retrieved Sources:** Includes an expandable section to display the document chunks retrieved from the campus handbook, allowing users to inspect the context used for answer generation.

## Technologies Used

- Python
- Streamlit
- FastAPI (backend communication)
- Requests (API communication)

## Running the Application

1. Ensure that the FastAPI backend is running.
2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the Streamlit application:

   ```bash
   streamlit run app.py
   ```

4. Open the local URL displayed in the terminal, usually:

   ```text
   http://localhost:8501
   ```

## Application Workflow

1. The user selects a retrieval mode.
2. The user enters a question.
3. The frontend sends the question and selected retrieval mode to the FastAPI backend.
4. The backend performs the selected retrieval operation and generates an answer.
5. The frontend displays the generated answer.
6. The user can expand the **View Retrieved Sources** section to inspect the retrieved document chunks.

## Purpose

The frontend provides an interactive way to compare different retrieval strategies and understand how retrieval affects the relevance and accuracy of answers generated from the campus handbook.
