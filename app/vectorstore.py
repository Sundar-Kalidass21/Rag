from langchain_community.vectorstores.pgvector import PGVector

def get_pgvector_store(embeddings):
    CONNECTION_STRING = (
        "postgresql+psycopg://raguser:ragpass@localhost:5432/ragdb"
    )

    return PGVector(
        connection_string=CONNECTION_STRING,
        embedding_function=embeddings,
        collection_name="rag_phase2"
    )
