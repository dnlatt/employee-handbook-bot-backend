from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Pinecone
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pinecone import Pinecone as PineconeClient, ServerlessSpec
import os

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not PINECONE_API_KEY or not GOOGLE_API_KEY:
    raise ValueError("Please set PINECONE_API_KEY and GOOGLE_API_KEY in your .env file")

# 1. Read PDF with better text extraction
print("📖 Reading PDF...")
reader = PdfReader("src/data/employee-handbook.pdf")
text = ""
for page_num, page in enumerate(reader.pages):
    page_text = page.extract_text()
    # Add page number context
    text += f"\n\n--- Page {page_num + 1} ---\n"
    text += page_text

print(f"📄 Extracted {len(text)} characters from PDF")

# 2. Better text splitting - larger chunks with more overlap
print("✂️ Splitting text into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,  # Larger chunks to capture more context
    chunk_overlap=300,  # More overlap to ensure continuity
    separators=["\n\n", "\n", ". ", " ", ""]  # Better separation
)
docs = splitter.split_text(text)
print(f"📋 Created {len(docs)} text chunks")

# 3. Embeddings
print("🧠 Setting up embeddings...")
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY
)

# 4. Pinecone init
print("🌲 Connecting to Pinecone...")
pc = PineconeClient(api_key=PINECONE_API_KEY)

# Delete existing index to recreate with better data
index_name = "employee-handbook-index"
existing_indexes = [index.name for index in pc.list_indexes()]

if index_name in existing_indexes:
    print(f"🗑️ Deleting existing index '{index_name}' to recreate with better chunking...")
    pc.delete_index(index_name)
    import time
    time.sleep(30)  # Wait for deletion to complete

print(f"🔨 Creating new index '{index_name}'...")
pc.create_index(
    name=index_name,
    dimension=768,  # dimension for Google's embedding-001 model
    metric="cosine",
    spec=ServerlessSpec(
        cloud="aws",
        region="us-east-1"
    )
)
print(f"✅ Index '{index_name}' created successfully!")

# Wait for index to be ready
import time
time.sleep(30)

# 5. Upload with better metadata
print("📤 Uploading documents to Pinecone...")
try:
    index = pc.Index(index_name)
    
    # Generate embeddings and upload with better metadata
    embedded_docs = []
    for i, doc in enumerate(docs):
        vector = embeddings.embed_query(doc)
        embedded_docs.append({
            "id": f"chunk_{i}",
            "values": vector,
            "metadata": {
                "text": doc,
                "chunk_id": i,
                "chunk_size": len(doc)
            }
        })
    
    # Upload in batches
    batch_size = 100
    for i in range(0, len(embedded_docs), batch_size):
        batch = embedded_docs[i:i + batch_size]
        index.upsert(vectors=batch)
        print(f"📦 Uploaded batch {i//batch_size + 1}/{(len(embedded_docs)-1)//batch_size + 1}")
    
    print("✅ Handbook PDF successfully ingested into Pinecone!")
    
except Exception as e:
    print(f"❌ Error uploading to Pinecone: {e}")