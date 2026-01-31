import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Paths
base_dir = os.path.dirname(__file__)
db_dir = os.path.abspath(os.path.join(base_dir, "..", "db_v2"))

# Initialize embeddings (same as RAG engine)
embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-base",  # updated embedding
    model_kwargs={'device': 'cpu'}
)

# Load Vector Store
vectorstore = Chroma(
    persist_directory=db_dir,
    embedding_function=embeddings
)

# Your test query
query = "भक्तस्य देवसहाय्ये कथा?"

# Perform retrieval (top 5 relevant chunks)
docs = vectorstore.max_marginal_relevance_search(query, k=5, fetch_k=20)

print(f"Found {len(docs)} documents for query: '{query}'\n")
for i, doc in enumerate(docs):
    print(f"--- Document {i+1} ---")
    print(f"Source: {doc.metadata.get('source', 'Unknown')}")
    print(f"Content:\n{doc.page_content}\n")
    print("---------------------------\n")
