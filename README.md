# AmbedkarGPT-Intern-Task

This project is a command-line Q&A system that answers questions based on a provided text by Dr. B.R. Ambedkar. It uses a RAG (Retrieval-Augmented Generation) pipeline built with LangChain.

## Features

- Ingests text from a file.
- Splits the text into manageable chunks.
- Creates embeddings using HuggingFace sentence-transformers.
- Stores the embeddings in a ChromaDB vector store.
- Uses Ollama with the gemma3:4b-it-qat model to generate answers based on retrieved context.
- Due to VRAM constrainst Mistral 7B was not functional on local device.

## Setup and Installation

### Prerequisites

- Python 3.8+
- Ollama installed and running. You can download it from [https://ollama.ai/](https://ollama.ai/).

### 1. Clone the Repository

```bash
git clone <repository-url>
cd AmbedkarGPT-Intern-Task
```

### 2. Create a Virtual Environment

It is recommended to use a virtual environment to manage dependencies.

```bash
# For Windows
python -m venv venv
venv\Scripts\activate

# For macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

Install the required Python packages from `requirements.txt`.

```bash
pip install -r requirements.txt
```

### 4. Pull the Ollama Model

Download the gemma3:4b-it-qat model using Ollama.

```bash
ollama pull gemma3:4b-it-qat
```

If mistral 7B needs to be used
```bash
ollama pull mistral
```
and replace the model when loading LLM using Ollama().

## How to Run

1.  **Run the main script:**
    ```bash
    python main.py
    ```
2.  **First Run:** On the first run, the script will create the vector store (`db` directory) and the `data` directory containing the `speech.txt` file. This may take a few moments.
3.  **Ask Questions:** Once the setup is complete, you will be prompted to enter a question.
    ```
    --- Ambedkar Q&A Bot ---
    Enter a question (or type 'quit' to exit):
    ```
4.  **Exit:** To stop the application, type `quit` and press Enter.

## Project Structure

```
AmbedkarGPT-Intern-Task/
├── data/
│   └── speech.txt        # The source text file
├── db/                   # ChromaDB vector store (created on first run)
├── .env                  # Environment variables (if any)
├── main.py               # The main application script
├── README.md             # This file
└── requirements.txt      # Python dependencies
```
