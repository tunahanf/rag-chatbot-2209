# PDF RAG Chat Application

This project is a Retrieval-Augmented Generation (RAG) application that allows you to query your PDF documents using local AI models.

## Technologies Used

### Ollama

Ollama is a platform that allows you to run large language models (LLMs) locally. In this project, it is used for both embeddings and chat models:

- **Chat Model**: `gemma3:4b` - Model used to answer your questions
- **Embedding Model**: `embeddinggemma` - Model used to create vector representations of documents

### ChromaDB

ChromaDB is used as a vector database. Text chunks separated from the PDF are converted to embeddings and stored in ChromaDB. This allows similarity search to be performed.

### MultiQueryRetriever

LangChain's MultiQueryRetriever creates different versions of the user's question using LLM. This approach:

- Overcomes the limitations of similarity search
- Finds more relevant documents
- Improves the quality of search results

### LangChain

LangChain framework is used to build the entire RAG pipeline:

- Document loading (PDF)
- Text splitting
- Embeddings and vector store
- Chain creation
- Prompt templating

## How It Works?

1. **PDF Loading**: PDF document is loaded using `UnstructuredPDFLoader`
2. **Text Splitting**: Text is split into 1000-character chunks using `RecursiveCharacterTextSplitter` (200 character overlap)
3. **Vectorization**: Each chunk is converted to embedding and saved in ChromaDB
4. **Querying**: When a user question comes in, MultiQueryRetriever creates different versions
5. **Context Finding**: The most relevant text chunks are retrieved from the vector database
6. **Response Generation**: LLM generates a response to the question along with the found context

## Installation

```bash
pip install gradio langchain langchain-ollama langchain-community chromadb langchain-text-splitters unstructured[pdf]
```

## Loading Models

To load Ollama models:

```bash
ollama pull gemma3:4b
ollama pull embeddinggemma
```

## Running

```bash
python app.py
```

## Files

- `main.py` - Original RAG pipeline (for Jupyter notebook)
- `app.py` - Chat application with Gradio interface
- `sartname.pdf` - PDF document to be queried
