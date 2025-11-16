import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.llms import Ollama

# Load environment variables from .env file
load_dotenv()

# Define the paths
DATA_DIR = "data"
DB_DIR = "db"
SPEECH_FILE = "speech.txt"

def create_vector_store():
    """
    Creates a ChromaDB vector store from the speech file and saves it to disk if it doesn't exist.
    """
    if not os.path.exists(DB_DIR):
        print("Creating vector store...")
        
        # Create the data directory if it doesn't exist
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)

        # Create the speech.txt file with the provided text
        speech_text = """The real remedy is to destroy the belief in the sanctity of the shastras. How do you expect to succeed if you allow the shastras to continue to be held as sacred and infallible? You must take a stand against the scriptures. Either you must stop the practice of caste or you must stop believing in the shastras. You cannot have both. The problem of caste is not a problem of social reform. It is a problem of overthrowing the authority of the shastras. So long as people believe in the sanctity of the shastras, they will never be able to get rid of caste. The work of social reform is like the work of a gardener who is constantly pruning the leaves and branches of a tree without ever attacking the roots. The real enemy is the belief in the shastras."""
        with open(os.path.join(DATA_DIR, SPEECH_FILE), "w") as f:
            f.write(speech_text)

        loader = DirectoryLoader(DATA_DIR, glob=f"**/{SPEECH_FILE}", loader_cls=TextLoader)
        
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        texts = text_splitter.split_documents(documents)
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = Chroma.from_documents(texts, embeddings, persist_directory=DB_DIR)
        print(f"Vector store created and saved to {DB_DIR}")
    else:
        print(f"Vector store already exists in {DB_DIR}")

def create_qa_chain():
    """
    Creates the Q&A chain using the Ollama model.
    """
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    
    # Set up the LLM from Ollama
    llm = Ollama(model="gemma3:4b-it-qat")

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever(search_kwargs={"k": 2}),
        return_source_documents=True
    )
    return chain

if __name__ == "__main__":
    create_vector_store()
    chain = create_qa_chain()

    print("\n--- Ambedkar Q&A Bot ---")
    while True:
        query = input("\nEnter a question (or type 'quit' to exit): ")
        if query.lower() == "quit":
            break
        
        result = chain.invoke({"query": query})
        
        print("\nAnswer:")
        print(result["result"])
        
        print("\nSource Documents:")
        for doc in result["source_documents"]:
            print(f"- {doc.metadata.get('source', 'Unknown')}")
