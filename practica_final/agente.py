from dotenv import load_dotenv

from langchain_openai import ChatOpenAI

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

from langchain_core.prompts import ChatPromptTemplate

from rag import cargar_vectorstore


# Cargar variables del archivo .env
load_dotenv()


def crear_agente():

    # Cargar el índice FAISS
    vectorstore = cargar_vectorstore()

    # Crear retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    # Modelo OpenAI
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    # Prompt que usará el modelo
    prompt = ChatPromptTemplate.from_template("""
    You are an academic RAG assistant.

    The document context is in English.
    The user may ask in Spanish or English.

    Use the provided context to answer the question.
    Always answer in Spanish.

    If the context is not related to the question, answer exactly:
    "No encuentro esa información en el documento."

    Context:
    {context}

    Question:
    {input}

    Answer in Spanish:
    """)

    # Cadena que combina contexto + LLM
    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    # Cadena RAG completa
    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    return retrieval_chain


if __name__ == "__main__":

    agente = crear_agente()

    pregunta = "What are the main applications of artificial intelligence in nutrition?"

    respuesta = agente.invoke({
        "input": pregunta
    })

    print("\nPregunta:")
    print(pregunta)

    print("\nRespuesta:")
    print(respuesta["answer"])