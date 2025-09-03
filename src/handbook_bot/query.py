from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pinecone import Pinecone as PineconeClient
import os

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Initialize clients
pc = PineconeClient(api_key=os.environ["PINECONE_API_KEY"])
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=os.environ["GOOGLE_API_KEY"]
)
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",  
    google_api_key=os.environ["GOOGLE_API_KEY"]
)

# Get the index
index = pc.Index("employee-handbook-index")

def query_handbook(question: str, top_k: int = 5):  # Increased to 5 chunks
    """Query the employee handbook"""
    print(f"🤖 Question: {question}")
    print("🔍 Searching...")
    
    # 1. Convert question to embedding
    query_embedding = embeddings.embed_query(question)
    
    # 2. Search Pinecone for similar content
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    
    # 3. Extract relevant text chunks
    relevant_texts = []
    for match in results['matches']:
        if 'text' in match['metadata'] and match['score'] > 0.6:  # Filter low-quality matches
            relevant_texts.append(match['metadata']['text'])
            print(f"📄 Found relevant chunk (score: {match['score']:.3f})")
    
    if not relevant_texts:
        return "❌ No relevant information found in the employee handbook."
    
    # 4. Create context for the LLM
    context = "\n\n".join(relevant_texts)
    
    # 5. Generate answer using LLM with better prompt
    prompt = f"""You are an AI assistant helping employees understand their company handbook. Based on the following excerpts from the employee handbook, provide a clear, comprehensive answer to the employee's question.

Employee Handbook Excerpts:
{context}

Employee Question: {question}

Instructions:
- Provide specific, actionable information from the handbook
- If the excerpts contain incomplete information, mention what additional sections might have more details
- Be helpful and professional
- If no relevant information is found, say so clearly

Answer:"""
    
    answer = llm.invoke(prompt)
    return answer.content

# Test queries
queries = [
    "What is the leave policy?",
    "What are the working hours?",
    "What is the dress code policy?",
    "How many vacation days do employees get?",
    "What is the remote work policy?"
]

for query in queries:
    try:
        result = query_handbook(query)
        print(f"📋 Answer: {result}")
        print("-" * 80)
    except Exception as e:
        print(f"❌ Error: {e}")
        print("-" * 80)