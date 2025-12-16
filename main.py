import os
import hashlib
import uuid
import pdfplumber
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from huggingface_hub import InferenceClient

# Load environment variables
load_dotenv()

# Initialize FastAPI
app = FastAPI(title="RAG QnA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
COLLECTION_NAME = "rag_documents"
VECTOR_SIZE = 768
EMBED_MODEL = "all-mpnet-base-v2"

# Initialize models and clients
embedder = SentenceTransformer(EMBED_MODEL)
qdrant = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)

# Initialize Qdrant collection if needed
if COLLECTION_NAME not in [c.name for c in qdrant.get_collections().collections]:
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=rest.VectorParams(size=VECTOR_SIZE, distance=rest.Distance.COSINE),
    )
    print(f"Created collection `{COLLECTION_NAME}` with vector size {VECTOR_SIZE}")
else:
    print(f"Collection `{COLLECTION_NAME}` already exists")

def compute_hash(content: str) -> str:
    """Creates an MD5 hash for the content to detect duplicates."""
    return hashlib.md5(content.encode()).hexdigest()

def extract_text(file: UploadFile) -> str:
    """Extracts text from uploaded PDF or TXT files."""
    if file.filename.endswith(".txt"):
        return file.file.read().decode("utf-8")
    elif file.filename.endswith(".pdf"):
        text = ""
        with pdfplumber.open(file.file) as pdf:
            for page in pdf.pages:
                text += page.extract_text() + "\n"
        return text
    else:
        raise HTTPException(status_code=400, detail="Only PDF or TXT supported")

def chunk_text(text: str, max_len: int = 1500) -> list:
    """Splits text into chunks of approximately max_len characters."""
    sentences = text.split(".")
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) < max_len:
            current += s + "."
        else:
            chunks.append(current.strip())
            current = s + "."
    if current:
        chunks.append(current.strip())
    return chunks

def query_huggingface_chat(question: str, context: str) -> str:
    """Queries the Hugging Face Inference API with the question and context."""
    client = InferenceClient(api_key=os.getenv("HF_API_KEY"))
    
    system_prompt = (
        "You are a helpful assistant answering questions using the provided context.\n"
        "If the answer is not contained in the context, say: 'I don't know.'\n"
        "Do not make up information. Be concise and clear."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    ]

    try:
        completion = client.chat.completions.create(
            model="mistralai/Mistral-7B-Instruct-v0.2", 
            messages=messages, 
            max_tokens=512,
            temperature=0.7
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"Error connecting to Hugging Face: {e}"

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Endpoint to upload and process a document."""
    text = extract_text(file)
    file_hash = compute_hash(text)

    # Check for duplicates
    points, _ = qdrant.scroll(collection_name=COLLECTION_NAME, with_payload=True)
    if any(pt.payload.get("file_hash") == file_hash for pt in points):
        return {"message": "File already processed"}

    # Chunk and embed
    chunks = chunk_text(text)
    embeddings = embedder.encode(chunks).tolist()

    # Store in Qdrant
    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            rest.PointStruct(
                id=str(uuid.uuid4()),
                vector=embeddings[i],
                payload={"text": chunks[i], "file_hash": file_hash}
            ) for i in range(len(chunks))
        ]
    )

    return {"message": f"File processed and {len(chunks)} chunks stored."}

@app.post("/ask")
async def ask(question: str = Form(...)):
    """Endpoint to answer a question based on uploaded documents."""
    q_emb = embedder.encode(question).tolist()
    
    search_result = qdrant.query_points(collection_name=COLLECTION_NAME, query=q_emb, limit=3)
    search = search_result.points

    if not search:
        return {"answer": "No relevant context found.", "context": ""}

    context = "\n".join([hit.payload.get("text", "") for hit in search])
    answer = query_huggingface_chat(question, context)

    return {"answer": answer, "context": context}
