from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings

app = FastAPI()

# Chroma Cloud client
client = chromadb.Client(
    Settings(
        chroma_api_impl="rest",
        chroma_server_host="api.trychroma.com",
        chroma_server_http_port=443,
        chroma_server_ssl_enabled=True,
       chroma_api_key=os.getenv("CHROMA_API_KEY")
    )
)

collection = client.get_or_create_collection(
    name="metadata_demo"
)

class VectorItem(BaseModel):
    id: str
    text: str
    embedding: List[float]
    metadata: Dict[str, Any]

class VectorBatch(BaseModel):
    items: List[VectorItem]

class QueryRequest(BaseModel):
    embedding: List[float]
    where: Optional[Dict[str, Any]] = None
    n_results: int = 5


@app.post("/ingest")
def ingest(batch: VectorBatch):
    collection.add(
        documents=[i.text for i in batch.items],
        embeddings=[i.embedding for i in batch.items],
        metadatas=[i.metadata for i in batch.items],
        ids=[i.id for i in batch.items]
    )
    return {"inserted": len(batch.items)}


@app.post("/query")
def query(req: QueryRequest):
    result = collection.query(
        query_embeddings=[req.embedding],
        where=req.where,
        n_results=req.n_results
    )
    return result
