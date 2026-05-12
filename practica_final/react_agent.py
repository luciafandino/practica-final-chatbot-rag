from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain.agents import AgentExecutor, create_react_agent
from langchain_openai import ChatOpenAI

from herramientas import (
    buscar_en_documento,
    buscar_en_internet
)


# Cargar variables del .env
load_dotenv()


def crear_agente_react():

    # Modelo OpenAI
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    # Herramientas disponibles
    tools = [
        buscar_en_documento,
        buscar_en_internet
    ]

    # Prompt personalizado ReAct
    template = """
    You are an academic assistant specialized in:
    - artificial intelligence
    - machine learning
    - deep learning
    - nutrition
    - health

    You have access to these tools:

    {tools}

    IMPORTANT RULES:
    - ALWAYS use buscar_en_documento first.
    - ONLY use buscar_en_internet if the document is insufficient.
    - ALWAYS answer in Spanish.
    - Keep answers concise and clear.

    When answering:
    - If information comes from the PDF, start with:
    [FUENTE: DOCUMENTO]

    - If information comes from internet, start with:
    [FUENTE: INTERNET]

    Use the following format:

    Question: the input question
    Thought: think about what to do
    Action: one of [{tool_names}]
    Action Input: the input for the action
    Observation: the result of the action
    Thought: I now know the final answer
    Final Answer: the final answer to the user

    Question: {input}
    Thought:{agent_scratchpad}
    """

    prompt = PromptTemplate.from_template(template)

    # Crear agente ReAct
    agent = create_react_agent(
        llm=llm,
        tools=tools,
        prompt=prompt
    )

    # Executor del agente
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=3,
        handle_parsing_errors=True
    )

    return agent_executor


if __name__ == "__main__":

    agente = crear_agente_react()

    pregunta = (
        "Resume en español las principales aplicaciones "
        "de IA en nutrición mencionadas en el documento."
    )

    respuesta = agente.invoke({
        "input": pregunta
    })

    print("\nRESPUESTA FINAL:\n")
    print(respuesta["output"])