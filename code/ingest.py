import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

import shutil

def run_ingestion():
    # Paths
    base_dir = os.path.dirname(__file__)
    data_dir = os.path.abspath(os.path.join(base_dir, "..", "data"))
    db_dir = os.path.abspath(os.path.join(base_dir, "..", "db_v2"))
    
    # Clear existing database to avoid stale data
    if os.path.exists(db_dir):
        print(f"Cleaning existing database at {db_dir}...")
        shutil.rmtree(db_dir)
        
    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found at {data_dir}")
        return

    # 1. Load Documents
    print("Loading documents...")
    # Supporting TXT and PDF
    pdf_loader = DirectoryLoader(data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    txt_loader = DirectoryLoader(data_dir, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    
    documents = pdf_loader.load() + txt_loader.load()
    
    if not documents:
        print("No documents found in data folder. Please add some .pdf or .txt files.")
        return

    # 2. Split Text
    print(f"Splitting {len(documents)} documents...")
    # Using more granular chunks for distinct stories
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=170)
    texts = text_splitter.split_documents(documents)
    print(f"Created {len(texts)} chunks.")

    # 3. Create Embeddings
    print("Initializing embedding model (multilingual)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-base",
        model_kwargs={'device': 'cpu'}
    )

    # 4. Create and Persist Vector Store
    print(f"Creating vector store at {db_dir}...")
    vectorstore = Chroma.from_documents(
        documents=texts,
        embedding=embeddings,
        persist_directory=db_dir
    )
    vectorstore.persist()
    print("Ingestion complete. Database saved.")

if __name__ == "__main__":
    run_ingestion()
