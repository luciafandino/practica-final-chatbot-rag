from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Ruta base del proyecto
# __file__ apunta a practica_final/rag.py
# parent.parent sube hasta la raíz del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent # con pathlib, el acceso a pdf_path funciona desde cualquier carpeta

# Ruta del PDF que vamos a usar como fuente de conocimiento
PDF_PATH = BASE_DIR / "datos" / "nutrients-16-01073-v2.pdf"

# Carpeta donde se guardará el índice vectorial de FAISS
INDEX_PATH = BASE_DIR / "datos" / "faiss_index"

def cargar_pdf():
    """
       Carga el PDF y devuelve una lista de documentos.
       Normalmente, PyPDFLoader devuelve un documento por página.
    """
    loader = PyPDFLoader(str(PDF_PATH))
    return loader.load()


def dividir_documentos(docs):
    """
       Divide el texto del PDF en fragmentos pequeños (los chunks).
       chunk_size=900: cada fragmento tendrá aproximadamente 500 caracteres.

       chunk_overlap=150: cada fragmento comparte 150 caracteres con el anterior.
       Esto ayuda a no perder contexto entre fragmentos.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150
    )
    return splitter.split_documents(docs)


def crear_vectorstore(chunks):
    """
       Convierte los chunks en embeddings y los guarda en FAISS.
       Un embedding es una representación numérica del significado del texto.
       FAISS permite buscar rápidamente los chunks más parecidos a una pregunta.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    # Guardamos el índice para no tener que reconstruirlo siempre
    vectorstore.save_local(str(INDEX_PATH))

    return vectorstore


def cargar_vectorstore():
    """
       Carga el índice FAISS ya creado previamente.
       Esto se usará más adelante cuando no queramos procesar otra vez el PDF.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    return FAISS.load_local(
        str(INDEX_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )


if __name__ == "__main__":
    # Cargamos el pdf
    docs = cargar_pdf()
    print(f"Páginas cargadas: {len(docs)}")

    # Dividimos el pdf en fragmentos
    chunks = dividir_documentos(docs)
    print(f"Chunks generados: {len(chunks)}")

    # Creamos el índice vectorial FAISS
    vectorstore = crear_vectorstore(chunks)
    print("Índice FAISS creado correctamente.")

    # Convertimos el FAISS en un retriever (k=3 significa que recuperará los 3 chunks más relevantes)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Probamos una pregunta
    pregunta = "What are the main applications of artificial intelligence in nutrition?"

    # Buscamos los fragmentos más relevantes del PDF
    resultados = retriever.invoke(pregunta)

    print("\nResultados recuperados:\n")
    for i, doc in enumerate(resultados, start=1):
        print(f"\n--- Resultado {i} ---")
        print(doc.page_content[:700])


    # TODO: conectar esto con un modelo de lenguaje para que no solo recupere fragmentos,
    #  sino que genere una respuesta final usando el PDF como contexto