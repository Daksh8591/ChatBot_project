import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# --- CONFIGURATION ---
DATA_PATH = "documents/"  # Put your PDF files in this folder
DB_PATH = "vector_db/"    # Where the database will be saved on your disk

def create_vector_db():
    """
    Reads PDFs, chunks them, converts to vectors, and saves to ChromaDB.
    """
    
    # 1. Load Documents
    print(f"Loading documents from {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Created folder {DATA_PATH}. Please put your PDFs there and run again!")
        return

    loader = PyPDFDirectoryLoader(DATA_PATH)
    documents = loader.load()
    print(f"Loaded {len(documents)} document pages.")

    # 2. Split Text into Chunks
    # We use RecursiveCharacterTextSplitter to keep related text together.
    # chunk_size=500: Each chunk is roughly 500 characters.
    # chunk_overlap=50: The last 50 chars of chunk 1 are repeated in chunk 2. 
    # This overlap ensures context isn't lost at the cut point.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    texts = text_splitter.split_documents(documents)
    print(f"Split into {len(texts)} chunks.")

    # 3. Initialize Embeddings Model
    # We use a free, high-quality model from HuggingFace. 
    # It runs locally on your CPU (no API key needed).
    print("Initializing embedding model (this might take a moment)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

    # 4. Create and Save Vector Database (Chroma)
    print("Creating vector database...")
    db = Chroma.from_documents(
        documents=texts, 
        embedding=embeddings, 
        persist_directory=DB_PATH
    )
    
    print(f"Success! Database saved to {DB_PATH}")

if __name__ == "__main__":
    create_vector_db()