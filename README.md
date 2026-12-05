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

**Project:** CampusHelp AI  
**File:** retriever.py
