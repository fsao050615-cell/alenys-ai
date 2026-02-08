from langchain.document_loaders import PyPDFLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma

# Cargar el PDF
loader = PyPDFLoader('~/Descargas/Stewart.pdf')
documents = loader.load()

# Dividir en fragmentos
from langchain.text_splitter import RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(documents)

# Usar un modelo de embeddings ligero
embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# Crear y guardar la base de datos vectorial
vectorstore = Chroma.from_documents(texts, embeddings, persist_directory='./stewart_db')
vectorstore.persist()