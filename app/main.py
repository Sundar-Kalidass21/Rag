from dotenv import load_dotenv
load_dotenv()

from app.loaders import load_documents
from app.splitters import split_documents
from app.embeddings import get_embeddings
from app.llm import get_llm
from app.rag_chain import build_rag_chain

def main():
    # Load docs
    docs = load_documents("data/rag_corpus.txt")

    # Split
    chunks = split_documents(docs)
    print(f"Chunks created: {len(chunks)}")

    # Embeddings + LLM
    embeddings = get_embeddings()
    llm = get_llm()

    # RAG
    rag_chain, retriever = build_rag_chain(chunks, embeddings, llm)

    # Query
    query = "Why is iterative tuning important for RAG systems?"

    answer = rag_chain.invoke(query)
    print("\nAnswer:\n", answer.content)

    print("\nSources:")
    docs = retriever.invoke(query)
    for doc in docs:
        print("-", doc.page_content[:100])

if __name__ == "__main__":
    main()
