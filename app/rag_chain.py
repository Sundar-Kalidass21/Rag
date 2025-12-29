from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from app.vectorstore import get_pgvector_store

def build_rag_chain(chunks, embeddings, llm):
    # Persist vectors in Postgres
    vectorstore = get_pgvector_store(embeddings)

    # Only embed once
    vectorstore.add_documents(chunks)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt = ChatPromptTemplate.from_template(
        """Answer the question using ONLY the context below.
If you don't know, say you don't know.

Context:
{context}

Question:
{question}

Answer:"""
    )

    rag_chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    return rag_chain, retriever
