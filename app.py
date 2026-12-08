from src.chat_with_docs.data_loader import load_all_documents
from src.chat_with_docs.embeddings import EmbeddingPipeline
from src.chat_with_docs.vectorstore import FaissVectorStore
from src.chat_with_docs.search import RAGSearch


if __name__=="__main__":
    #docs=load_all_documents("data")
    store= FaissVectorStore("faiss_store")
    #store.build_from_documents(docs)
    store.load()

    #print(store.query("What is RAG?", top_k=3))

    rag_search=RAGSearch()
    query="What is rag?"
    summary=rag_search.search_and_summarize(query,top_k=3)
    print("Summary:", summary)
    

