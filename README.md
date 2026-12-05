# vectorForge_learningPhase_RAG
RAG based task of vector forge learning phase.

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

# Backend.py

## About

This file contains the backend part of my CampusHelp AI project. The main purpose of this file is to connect the retrieval system with an LLM and generate answers based on the information retrieved from the college handbook.

I have used FastAPI to create the backend API and Hugging Face InferenceClient to communicate with the LLM.

## 1. FastAPI Setup

First, I initialize FastAPI, which is used to create the API through which the frontend can communicate with the backend.

I also load the environment variables using `python-dotenv` so that my Hugging Face API token is not directly written in the code.

## 2. Hugging Face LLM Setup

I use Hugging Face's `InferenceClient` to connect to an instruction-tuned language model.

The model receives the user's question along with the retrieved context and generates an appropriate answer.

The Hugging Face token is stored in the `.env` file for security.

## 3. Query Input

I have created a Pydantic model called `QueryRequest` that defines the input format accepted by the API.

It accepts two parameters:

- `query` – The question asked by the user.
- `search_mode` – The retrieval method selected by the user.

The available search modes are:

- `keyword`
- `semantic`
- `hybrid`
- `none`

## 4. Retrieval

The backend imports the three search functions from `retriever.py`.

Depending on the search mode selected by the user, the corresponding retrieval function is called.

- Keyword mode uses BM25.
- Semantic mode uses ChromaDB.
- Hybrid mode combines both methods using RRF.
- None mode skips retrieval completely.

For the first three modes, the top 3 retrieved chunks are selected.

## 5. Prompt Creation

After retrieving the relevant chunks, I combine their text and chunk IDs to create the context for the LLM.

I use a prompt that instructs the model to answer using only the provided handbook context.

The prompt also tells the model to cite the chunk IDs used in the answer and to respond with a fixed message if the required information is not available in the context.

For the `none` mode, the LLM receives only the user's question without any retrieved context.

## 6. Answer Generation

The constructed prompt is sent to the Hugging Face model using `client.chat_completion()`.

The model processes the prompt and generates the final answer.

I have also added exception handling to handle errors during LLM generation.

## 7. API Response

Finally, the backend returns a JSON response containing:

- `answer` – The answer generated by the LLM.
- `sources` – The list of retrieved chunks, including their IDs and text.

This allows the frontend to display both the generated answer and the sources used to generate it.

## 8. How to Run

First, install the required libraries:

```bash
pip install -r requirements.txt
```

Make sure your `.env` file contains your Hugging Face token.

Then start the FastAPI server:

```bash
uvicorn backend:app --reload
```

Open the following URL in your browser to test the API:

http://localhost:8000/docs

Here, I can test the `/ask` endpoint by providing a question and selecting different search modes.

---

**Project:** CampusHelp AI  
**File:** backend.py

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