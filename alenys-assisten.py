import subprocess
import sys
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

class AlenysAI:
    def __init__(self, model_name="alenys-ai"):
        self.model_name = model_name
        # Cargar la base de datos vectorial
        self.embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        self.vectorstore = Chroma(persist_directory='./stewart_db', embedding_function=self.embeddings)
    
    def get_relevant_context(self, query, k=2):
        """Recupera fragmentos relevantes del libro de Stewart"""
        docs = self.vectorstore.similarity_search(query, k=k)
        return "\n\n".join([doc.page_content for doc in docs])
    
    def generate_response(self, user_input):
        # Obtener contexto relevante
        context = self.get_relevant_context(user_input)
        
        # Construir el prompt
        prompt = f"""
        Contexto del libro de Stewart (para referencia):
        {context}

        Pregunta del usuario: {user_input}

        Responde como Alenys AI, siguiendo las instrucciones del sistema.
        """
        
        # Ejecutar el modelo con Ollama
        cmd = ["ollama", "run", self.model_name, prompt]
        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')
        
        return result.stdout

def main():
    ai = AlenysAI()
    print("Alenys AI - Asistente de Cálculo (basado en Stewart)")
    print("Escribe 'salir' para terminar.\n")
    
    while True:
        user_input = input("> ")
        if user_input.lower() == 'salir':
            break
        
        response = ai.generate_response(user_input)
        print("\n" + response + "\n")

if __name__ == "__main__":
    main()