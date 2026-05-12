# Chatbot RAG - IA en Nutrición

Práctica final del taller:

**“Construyendo asistentes inteligentes para entornos reales”**

## Descripción

Este proyecto implementa un chatbot agéntico especializado en inteligencia artificial aplicada a nutrición y salud.

El sistema utiliza:
- RAG (Retrieval-Augmented Generation)
- embeddings y búsqueda vectorial
- guardarraíles temáticos
- búsqueda web como respaldo
- un agente ReAct con LangChain
- interfaz web con Streamlit

## Funcionalidades

### Interfaz Streamlit
- Chat interactivo
- Historial persistente durante la sesión
- Respuestas mostradas en formato conversacional

### Guardarraíles
- Clasificación de preguntas relevantes/irrelevantes mediante LLM
- Bloqueo de preguntas fuera del dominio temático

### RAG
- Carga e indexación de PDF académico
- División en chunks
- Embeddings semánticos
- Recuperación de contexto relevante

### Agente ReAct
- Uso prioritario del documento
- Uso de búsqueda web como respaldo
- Respuestas en español
- Indicación de la fuente utilizada

## Arquitectura del sistema
Usuario → Streamlit → Guardarraíl → Agente ReAct

Herramientas disponibles:
1. `buscar_en_documento`
2. `buscar_en_internet`

El agente prioriza el documento académico y utiliza internet únicamente como respaldo.

## Tecnologías utilizadas
- Python
- Streamlit
- LangChain
- OpenAI GPT-4o-mini
- FAISS
- HuggingFace Embeddings
- DuckDuckGoSearchRun

## Instalación
pip install -r requirements.txt

## Ejecución
streamlit run practica_final/app.py
