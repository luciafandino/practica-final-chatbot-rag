from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


load_dotenv()


def clasificar_pregunta(pregunta: str) -> str:
    """
    Clasifica si la pregunta es relevante o irrelevante
    para el documento sobre IA, ML, DL y nutrición.
    """

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    system_prompt = """
    Eres un clasificador de preguntas para un chatbot académico.

    El chatbot está especializado en IA aplicada a nutrición.

    Tu tarea es decidir si la pregunta pertenece al dominio temático del chatbot.
    NO debes decidir si la respuesta aparece literalmente en el documento.

    Debes responder SOLO con una palabra:
    relevante
    irrelevante

    Clasifica como relevante cualquier pregunta sobre:
    - inteligencia artificial
    - machine learning
    - deep learning
    - nutrición
    - dieta
    - salud
    - aplicaciones de IA en nutrición
    - aplicaciones de IA en salud
    - avances recientes de IA en nutrición
    - tendencias actuales de IA en nutrición
    - limitaciones, metodología, resultados o conclusiones del documento

    IMPORTANTE:
    Las preguntas que pidan información reciente, actual o de años como 2025, 2026 o 2027
    son relevantes si tratan sobre IA, nutrición, dieta o salud.

    Clasifica como irrelevante preguntas sobre:
    - fútbol
    - política
    - música
    - viajes
    - ocio
    - videojuegos
    - recetas de cocina no relacionadas con IA, nutrición o salud
    - cualquier tema general sin relación con IA o nutrición

    Ejemplos:

    Pregunta: ¿Qué aplicaciones de IA en nutrición menciona el documento?
    Respuesta: relevante

    Pregunta: ¿Qué avances recientes hay en IA aplicada a nutrición en 2026?
    Respuesta: relevante

    Pregunta: ¿Quién ganó el mundial de fútbol?
    Respuesta: irrelevante

    Pregunta: Dame una receta de tortilla de patatas.
    Respuesta: irrelevante

    No expliques nada.
    Responde únicamente relevante o irrelevante.
    """

    respuesta = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=pregunta)
    ])

    return respuesta.content.strip().lower()


def es_pregunta_relevante(pregunta: str) -> bool:
    """
    Devuelve True si la pregunta es relevante.
    """
    clasificacion = clasificar_pregunta(pregunta)
    return clasificacion == "relevante"


def es_pregunta_valida(pregunta: str) -> bool:
    """
    Valida que la pregunta no esté vacía.
    """
    return bool(pregunta.strip()) and len(pregunta.strip()) >= 3