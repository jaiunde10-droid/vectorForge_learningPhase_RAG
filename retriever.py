import os
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from  langchain_chroma import Chroma
from rank_bm25 import BM25Okapi

#document loading
loader = PyPDFLoader("data/campus_handbook.pdf")

documents = loader.load()

#text splitting
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

for i, chunk in enumerate(chunks):
    chunk.metadata["chunk_id"] = f"chunk_{i}"

print("Total chunks:", len(chunks))

# embeddibg and vector database creation
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="campus_handbook",
    persist_directory="./chroma_db",
    ids=[chunk.metadata["chunk_id"] for chunk in chunks]
)


def tokenize(text):
    return re.findall(r"\w+", text.lower())


tokenized_chunks = [
    tokenize(chunk.page_content)
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_chunks)

def keyword_search(query,k=3):

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key = lambda x:scores[x],
        reverse = True
    )

    return [chunks[i] for i in ranked_indices[:3]]

def semantic_search(query,k=3):
    results = vectorstore.similarity_search(
        query,
        k=k
    )

    return results

def hybrid_search(query,k=3):

    keyword_results = keyword_search(query,k)
    semantic_results = semantic_search(query,k)

    rrf_scores = {}
    chunk_lookup = {}

    for rank,chunk in enumerate(keyword_results):
        chunk_id = chunk.metadata["chunk_id"]

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + 1 / (60 + rank)
        )

        chunk_lookup[chunk_id] = chunk

    for rank, chunk in enumerate(semantic_results, start=1):

        chunk_id = chunk.metadata["chunk_id"]

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + 1 / (60 + rank)
        )

        chunk_lookup[chunk_id] = chunk

    ranked_ids = sorted(
        rrf_scores,
        key=lambda x: rrf_scores[x],
        reverse=True
    )

    return [chunk_lookup[chunk_id1] for chunk_id1 in ranked_ids[:k]]

if __name__ == "__main__":
    query = "What are the hostel rules?"

    print("Testing keyword search...")

    results = keyword_search(query, k=3)

    for chunk in results:
        print(chunk.metadata["chunk_id"])
        print(chunk.page_content)


