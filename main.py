from langchain_ollama.llms import OllamaLLM #conecta código con un modelo local
from langchain_core.prompts import ChatPromptTemplate #estructura el prompt que le mandarás al modelo
from vector import retriever #es tu sistema de búsqueda (vector DB), el que trae info relevante

model = OllamaLLM(model="llama3.2")

#contextualiza el modelo 
#contexto dinámico → {reviews}
#pregunta del usuario → {question}
template = """ 
Eres un experto en responder preguntas sobre restaurantes de pizza.

Aquí hay algunas reseñas relevantes: {reviews}

Aquí está la pregunta: {question}
"""

prompt = ChatPromptTemplate.from_template(template) #Convierte el texto en un objeto que LangChain puede usar dinámicamente.

chain = prompt | model #"lo que salga del prompt se pasa al modelo"

while True: #el usuario reliamente puede hacer varias preguntas, así que se mantiene en un loop hasta que decida salir.
    print("\n\n-------------------------------")
    question = input("Haz tu pregunta (q para salir): ")
    print("\n\n")
    if question == "q":
        break
    
    reviews = retriever.invoke(question) #Retriever (RAG real)
    result = chain.invoke({"reviews": reviews, "question": question}) #Pasa las reseñas y la pregunta al modelo
    print(result)