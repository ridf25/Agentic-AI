from src.chat_with_docs.search import RAGSearch


if __name__=="__main__":
    # RAGSearch loads the saved FAISS index from faiss_store/, or builds it
    # from the PDFs in data/ the first time (delete faiss_store/ to rebuild).
    rag_search=RAGSearch()
    query="What is rag?"
    result=rag_search.answer(query,top_k=3)
    print("Answer:", result.answer)
    print("Sources:")
    for s in result.sources:
        print(f"  [{s.id}] {s.source}, page {s.page}")
