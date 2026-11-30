from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

# 1: Load Embedding Model

model_name="BAAI/bge-small-en-v1.5"

embeddings=HuggingFaceBgeEmbeddings(
    model_name=model_name,
    model_kwargs={"device":"cpu"},
    encode_kwargs={"normalize_embeddings":True}
)

print("Embedding model loaded successfuly.")

# 2. Load and Split Text File

with open("sample.txt","r",encoding="utf-8") as f:
    text=f.read()

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

documents=text_splitter.create_documents([text])

print(f"Total chunks created : {len(documents)}")

# 3: Create FAISS Vector Store
vectorstore=FAISS.from_documents(documents,embeddings)

# Save index locally
vectorstore.save_local("faiss_index")

print("FAISS index created successfully.")

# 4: Test Retrieval (IMPORTANT)
query="What is this document about ?"
retriever=vectorstore.as_retriever()

results=retriever.invoke(query)

print("\n Top retrieved chunk:\n")
print(results[0].page_content)
