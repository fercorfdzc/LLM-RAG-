from langchain_ollama import OllamaEmbeddings #convierte texto en vectores
from langchain_chroma import Chroma #base de datos vectorial (tipo FAISS pero persistente)
from langchain_core.documents import Document #estructura estándar de LangChain
import os
import pandas as pd

df = pd.read_csv("realistic_restaurant_reviews.csv") #lee dataset
embeddings = OllamaEmbeddings(model="mxbai-embed-large")  #Este modelo convierte texto → vector numérico

db_location = "./chrome_langchain_db" #Si la carpeta NO existe → crea la DB
add_documents = not os.path.exists(db_location) #si la carpeta existe, no agregues documentos (asume que ya están), si no existe, agrega documentos (porque es la primera vez)

if add_documents: #crea documento solo si no existe 
    documents = []
    ids = []
    
    for i, row in df.iterrows():
        document = Document(
            page_content=row["Title"] + " " + row["Review"],
            metadata={"rating": row["Rating"], "date": row["Date"]},
            id=str(i)
        )
        ids.append(str(i)) #ID único para cada documento, aquí simplemente uso el índice del DataFrame como ID
        documents.append(document) #se guarda el documento en la lista de documentos para meterlos a croma después
        
vector_store = Chroma( #Crear vector store
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents: #inserta los documentos solo la primera vez 
    vector_store.add_documents(documents=documents, ids=ids)
    
retriever = vector_store.as_retriever( #busca las 5 reseñas más relevantes para la pregunta del usuario
    search_kwargs={"k": 5}
)