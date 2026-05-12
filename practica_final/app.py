import streamlit as st

from guardrails import es_pregunta_valida, es_pregunta_relevante
from react_agent import crear_agente_react


st.set_page_config(
    page_title="Chatbot RAG - IA en Nutrición",
    page_icon="🤖",
    layout="centered"
)


st.title("🤖 Chatbot RAG")
st.subheader("PDF: IA, Machine Learning y Deep Learning en Nutrición")

st.write(
    "Haz preguntas sobre el documento académico. "
    "El sistema prioriza la información del PDF y puede usar internet como respaldo."
)


if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

if "agente" not in st.session_state:
    st.session_state.agente = crear_agente_react()


for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["rol"]):
        st.write(mensaje["contenido"])


pregunta = st.chat_input("Escribe tu pregunta aquí...")


if pregunta:

    st.session_state.mensajes.append({
        "rol": "user",
        "contenido": pregunta
    })

    with st.chat_message("user"):
        st.write(pregunta)

    if pregunta.lower() in ["salir", "exit", "quit"]:
        respuesta = "Chatbot finalizado."

    elif not es_pregunta_valida(pregunta):
        respuesta = "Por favor, escribe una pregunta válida."

    elif not es_pregunta_relevante(pregunta):
        respuesta = (
            "Lo siento, solo puedo responder preguntas relacionadas con el documento: "
            "inteligencia artificial, machine learning, deep learning, nutrición, dieta, salud, "
            "metodología, aplicaciones, limitaciones o conclusiones del artículo."
        )

    else:
        with st.spinner("Buscando información..."):
            resultado = st.session_state.agente.invoke({
                "input": pregunta
            })

            respuesta = resultado["output"]

    st.session_state.mensajes.append({
        "rol": "assistant",
        "contenido": respuesta
    })

    with st.chat_message("assistant"):
        st.write(respuesta)

 # Las preguntas que le he hecho al chatbot para probar son:
    # ¿Qué aplicaciones de IA en nutrición menciona el artículo?
    # ¿Cuál es el objetivo de la revisión sistemática?
    # ¿Habla el documento sobre fútbol? -> para esta última debería responder que no encuentra esa info en el documento
    # ¿Qué avances recientes hay en IA aplicada a nutrición en 2026?