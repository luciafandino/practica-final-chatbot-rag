from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

from rag import cargar_vectorstore


@tool
def buscar_en_documento(pregunta: str) -> str:
    """
    Busca información relevante dentro del PDF indexado.
    Debe usarse como primera opción para preguntas sobre IA, ML, DL y nutrición.
    """

    vectorstore = cargar_vectorstore()

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    documentos = retriever.invoke(pregunta)

    if not documentos:
        return "No encuentro esa información en el documento."

    contenido = []

    for doc in documentos:
        pagina = doc.metadata.get("page")
        texto = doc.page_content[:1200]

        contenido.append(
            f"[Página {pagina + 1 if pagina is not None else 'desconocida'}]\n{texto}"
        )

    return "\n\n".join(contenido)


@tool
def buscar_en_internet(pregunta: str) -> str:
    """
    Busca información actualizada en internet.
    Solo debe usarse si el documento no contiene información suficiente
    o si la pregunta requiere datos actuales.
    """

    buscador = DuckDuckGoSearchRun()
    return buscador.run(pregunta)