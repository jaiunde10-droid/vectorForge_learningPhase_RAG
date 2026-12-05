import os
import re

from langchain_community.document_loaders import PyPDFLoader

#document loading
loader = PyPDFLoader("data/campus_handbook.pdf")

documents = loader.load()
