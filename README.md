# Multilingual Knowledge Base

A multilingual RAG (Retrieval-Augmented Generation) system that processes and retrieves information from medical documents in English and Urdu. The system uses advanced embedding models and vector search to enable efficient cross-lingual information retrieval.

## Features

- 🌐 Multilingual Support (English and Urdu)
- 📄 PDF Document Processing
- 🔍 Advanced Semantic Search
- 🤖 Multiple Embedding Models Support
- 📊 Vector Database Integration (Pinecone)
- 🕷️ Automated Medical Document Scraping

## Project Structure

```
.
├── scrapper/
│   ├── medlineplus_pdf_scraper.py   # Scrapes medical documents from MedlinePlus
│   └── data/
│       └── medlineplus/
│           ├── english/             # English PDFs storage
│           └── urdu/                # Urdu PDFs storage
│
├── rag_implementation/
│   ├── process_documents.py         # Document processing and embedding generation
│   ├── query_embeddings.py          # Query processing and vector search
│   └── results/                     # Query results storage
```

## Setup

1. Clone the repository:
```bash
git clone [repository-url]
cd Multilingual-Knowledge-Base
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Environment Setup:
   - Create a `.env` file in the root directory
   - Add your Pinecone credentials:
   ```
   PINECONE_API_KEY=your_api_key
   PINECONE_INDEX1=your_384d_index
   PINECONE_INDEX2=your_768d_index
   ```

## Usage

### 1. Scraping Medical Documents

To scrape medical documents from MedlinePlus:
```bash
python scrapper/medlineplus_pdf_scraper.py
```

### 2. Processing Documents

To process documents and generate embeddings:
```bash
python rag_implementation/process_documents.py
```

### 3. Querying the Knowledge Base

Use the query system to search across documents:
```bash
python rag_implementation/query_embeddings.py
```

## Supported Models

The system supports multiple embedding models:
- `mpnet-base`: Multilingual MPNet (768 dimensions)
- `minilm-l12`: Multilingual MiniLM (384 dimensions)
- `all-mpnet`: All-MPNet (768 dimensions)

## Vector Database

The project uses Pinecone as the vector database with:
- 384-dimensional index for lighter models
- 768-dimensional index for full-size models

## Contributing

Feel free to open issues or submit pull requests for any improvements.
