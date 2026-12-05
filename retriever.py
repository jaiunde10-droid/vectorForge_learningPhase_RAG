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


