import os
import faiss
import numpy as np
import pickle
from typing import List, Any
from src.chat_with_docs.embeddings import EmbeddingPipeline

class FaissVectorStore:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index = None
        self.metadata = []
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # One EmbeddingPipeline (and so one SentenceTransformer load) per store,
        # shared by indexing and querying so both use the same model.
        self.emb_pipe = EmbeddingPipeline(model_name=embedding_model, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.model = self.emb_pipe.model

    def build_from_documents(self, documents: List[Any]):
        print(f"[INFO] Building vector store from {len(documents)} raw documents...")
        # A build starts from scratch, so rebuilding never duplicates vectors.
        self.index = None
        self.metadata = []
        chunks = self.emb_pipe.chunk_documents(documents)
        embeddings = self.emb_pipe.embed_chunks(chunks)
        metadatas = [self._chunk_metadata(chunk) for chunk in chunks]
        self.add_embeddings(np.array(embeddings).astype('float32'), metadatas)
        self.save()
        print(f"[INFO] Vector store built and saved to {self.persist_dir}")

    @staticmethod
    def _chunk_metadata(chunk: Any) -> dict:
        """Keep the chunk text plus where it came from, for citations."""
        source_path = chunk.metadata.get("source", "")
        page_index = chunk.metadata.get("page")  # PyPDFLoader pages are 0-based
        return {
            "text": chunk.page_content,
            "source": os.path.basename(source_path) if source_path else "unknown",
            "source_path": source_path,
            "page": page_index + 1 if isinstance(page_index, int) else None,  # 1-based, as shown in PDF viewers
        }

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        if metadatas:
            self.metadata.extend(metadatas)
        print(f"[INFO] Added {embeddings.shape[0]} vectors to Faiss index.")

    def save(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        faiss.write_index(self.index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[INFO] Saved Faiss index and metadata to {self.persist_dir}")

    #Load the vectorstore
    def load(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"[INFO] Loaded Faiss index and metadata from {self.persist_dir}")

    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        D, I = self.index.search(query_embedding, top_k)
        results = []
        for idx, dist in zip(I[0], D[0]):
            # FAISS pads with -1 when top_k exceeds the number of vectors;
            # self.metadata[-1] would silently return the last chunk.
            if idx < 0 or idx >= len(self.metadata):
                continue
            results.append({"index": int(idx), "distance": float(dist), "metadata": self.metadata[idx]})
        return results

    #To search for the query in vextorstore
    def query(self, query_text: str, top_k: int = 5):
        print(f"[INFO] Querying vector store for: '{query_text}'")
        query_emb = self.model.encode([query_text]).astype('float32')
        return self.search(query_emb, top_k=top_k)