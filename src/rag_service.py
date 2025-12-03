# rag_multidoc.py

import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma

from sentence_transformers import CrossEncoder

load_dotenv()  # Load environment variables from .env file

pdf_paths = [
    "project/docs/network_flow.pdf",
    "project/docs/Thesis_Sravya.pdf"
]

docs = []
for pdf in pdf_paths:
    loader = PyPDFLoader(pdf)
    pages = loader.load()
    for p in pages:
        p.metadata["source"] = os.path.basename(pdf)
    docs.extend(pages)

print(f"Loaded {len(docs)} pages from {len(pdf_paths)} PDFs")


splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150
)

chunks = splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory="./chroma_db"
)

print("Embeddings stored in Chroma!")


retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 8, "lambda_mult": 0.15}
)

reranker = CrossEncoder("BAAI/bge-reranker-large")


def rerank(query, docs, top_k=4):
    pairs = [[query, d.page_content] for d in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:top_k]]


llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.0
)


query = "What are the similarities between my thesis and network coding concepts?"


initial_docs = retriever.invoke(query)
final_docs = rerank(query, initial_docs, top_k=4)
context = "\n\n---\n\n".join(d.page_content for d in final_docs)


rag_prompt = f"""
You are an expert research assistant.

Your job is to COMBINE information from ALL context chunks.
Integrate ideas across different documents (thesis + network flow paper).
Do NOT add any outside knowledge.
If any part is missing from the context, state that clearly.

CONTEXT (multiple documents):
{context}

QUESTION:
{query}

FINAL ANSWER (combined and context-only):
"""

response = llm.invoke(rag_prompt)

print("\n" + "=" * 70)
print("QUESTION:", query)
print("\nANSWER:")
print(response.content)

print("\nSOURCE CHUNKS USED:")
for i, doc in enumerate(final_docs):
    print(f"\n--- Source {i+1}: {doc.metadata.get('source')} (page {doc.metadata.get('page')}) ---")
    print(doc.page_content[:450] + "...")
print("=" * 70)
