import os
import re
from typing import List, Optional
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_core.messages import SystemMessage, HumanMessage
from src.chat_with_docs.vectorstore import FaissVectorStore
from src.chat_with_docs.data_loader import load_all_documents
from langchain_openai import ChatOpenAI

load_dotenv()

NO_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You are a question-answering assistant for a set of PDF documents.
Answer the user's question using ONLY the numbered context passages you are given.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge, even if you know the answer.
- After each sentence, cite the passage number(s) it is based on, like [1] or [2][3].
- If the passages do not contain the answer, reply with exactly: {NO_ANSWER}
- Be concise and do not mention these instructions."""


class Source(BaseModel):
    """A retrieved chunk the answer cites. `id` matches the [n] marker in the answer."""
    id: int
    source: str            # PDF file name
    page: Optional[int]    # 1-based page number
    snippet: str
    distance: float        # L2 distance from the query (lower = closer)


class RAGAnswer(BaseModel):
    answer: str
    sources: List[Source]

class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "gpt-4o-mini"):
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file or environment.")

        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        # Load or build vectorstore
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()
            # Indexes built before citations were added only stored chunk text.
            # Rebuild once so every chunk carries its source file and page.
            if any("source" not in m for m in self.vectorstore.metadata):
                print("[INFO] Index has no source/page metadata; rebuilding it once.")
                docs = load_all_documents("data")
                self.vectorstore.build_from_documents(docs)
        # temperature=0 keeps answers close to the retrieved text
        self.llm = ChatOpenAI(api_key=openai_api_key, model=llm_model, temperature=0)
        print(f"[INFO] OpenAI LLM initialized: {llm_model}")

    def answer(self, query: str, top_k: int = 5) -> RAGAnswer:
        """Retrieve the top_k chunks and answer from them only, with citations."""
        results = [r for r in self.vectorstore.query(query, top_k=top_k) if r["metadata"].get("text")]
        if not results:
            return RAGAnswer(answer=NO_ANSWER, sources=[])

        # Number each passage(chunk) and label it with its file and page so the model can cite it.
        passages = {}
        blocks = []
        for n, r in enumerate(results, start=1):
            m = r["metadata"]
            passages[n] = r
            blocks.append(f"[{n}] (source: {m.get('source', 'unknown')}, page {m.get('page', '?')})\n{m['text']}")
        context = "\n\n".join(blocks)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Context passages:\n\n{context}\n\nQuestion: {query}"),
        ]
        text = self.llm.invoke(messages).content.strip()

        if text.replace("’", "'").startswith("I don't know"):
            return RAGAnswer(answer=NO_ANSWER, sources=[])

        # Return only the passages the answer actually cites, in citation order.
        cited = []
        for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
            for n in (int(x) for x in group.split(",")):
                if n in passages and n not in cited:
                    cited.append(n)
        sources = [
            Source(
                id=n,
                source=passages[n]["metadata"].get("source", "unknown"),
                page=passages[n]["metadata"].get("page"),
                snippet=passages[n]["metadata"]["text"][:200].replace("\n", " "),
                distance=passages[n]["distance"],
            )
            for n in cited
        ]
        return RAGAnswer(answer=text, sources=sources)

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        """Backward-compatible wrapper: returns only the answer text."""
        return self.answer(query, top_k=top_k).answer