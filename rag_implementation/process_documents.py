import os
from pathlib import Path
import PyPDF2
import re
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dotenv import load_dotenv
import numpy as np
from datetime import datetime

if os.name == 'nt':
    os.system('chcp 65001')

CHUNK_CONFIGS = {
    'fixed': {'size': 200, 'overlap': 50},
    'sentence': {'max_size': 200, 'min_size': 50},
    'paragraph': {'max_size': 300, 'min_size': 100}
}

MODEL_CONFIGS = {
    'mpnet-base': {
        'path': 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
        'dimension': 768
    },
    'minilm-l12': {
        'path': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
        'dimension': 384
    },
    'all-mpnet': {
        'path': 'sentence-transformers/all-mpnet-base-v2',
        'dimension': 768
    }
}

def read_pdf(pdf_path, language):
    """Read PDF while preserving original text formatting."""
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text_parts = []
            
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    if language.lower() == 'urdu':
                        text = re.sub(r'\s*\n\s*', '\n', text)
                    else:
                        text = re.sub(r'\s+', ' ', text)
                    text_parts.append(text.strip())
            
            return '\n'.join(text_parts)
    except Exception as e:
        return None

def create_fixed_chunks(text, size, overlap, language):
    """Create fixed-size chunks with language-specific handling."""
    if language.lower() == 'urdu':
        lines = text.split('\n')
        chunks = []
        current_chunk = []
        current_length = 0
        
        for line in lines:
            if not line.strip():
                continue
                
            if current_length + len(line) > size and current_chunk:
                chunks.append('\n'.join(current_chunk))
                overlap_lines = current_chunk[-2:] if len(current_chunk) > 2 else current_chunk
                current_chunk = overlap_lines + [line]
                current_length = sum(len(l) for l in current_chunk)
            else:
                current_chunk.append(line)
                current_length += len(line)
        
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
    else:
        words = text.split()
        chunks = [
            ' '.join(words[i:i + size])
            for i in range(0, len(words), size - overlap)
            if len(words[i:i + size]) >= size // 2
        ]
    
    return chunks

def create_sentence_chunks(text, max_size, min_size, language):
    """Create sentence-based chunks preserving original formatting."""
    if language.lower() == 'urdu':
        sentences = re.split(r'(?<=[۔؟!.])\s*(?=\S)', text)
    else:
        sentences = re.split(r'(?<=[.!?])\s*', text)
    
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        new_length = len(sentence) if language.lower() == 'urdu' else len(sentence.split())
        chunk_max_size = max_size * 2 if language.lower() == 'urdu' else max_size
        
        if current_length + new_length > chunk_max_size and current_chunk:
            chunks.append('\n'.join(current_chunk) if language.lower() == 'urdu' else ' '.join(current_chunk))
            current_chunk = [sentence]
            current_length = new_length
        else:
            current_chunk.append(sentence)
            current_length += new_length
    
    if current_chunk:
        chunks.append('\n'.join(current_chunk) if language.lower() == 'urdu' else ' '.join(current_chunk))
    
    return chunks

def create_paragraph_chunks(text, max_size, min_size, language):
    """Create paragraph-based chunks preserving original formatting."""
    if language.lower() == 'urdu':
        paragraphs = re.split(r'\n\s*\n', text)
    else:
        paragraphs = re.split(r'\n\s*\n|\s{2,}', text)
    
    chunks = []
    current_chunk = []
    current_length = 0
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        
        new_length = len(para) if language.lower() == 'urdu' else len(para.split())
        chunk_max_size = max_size * 2 if language.lower() == 'urdu' else max_size
        
        if current_length + new_length > chunk_max_size and current_chunk:
            chunks.append('\n\n'.join(current_chunk) if language.lower() == 'urdu' else ' '.join(current_chunk))
            current_chunk = [para]
            current_length = new_length
        else:
            current_chunk.append(para)
            current_length += new_length
    
    if current_chunk:
        chunks.append('\n\n'.join(current_chunk) if language.lower() == 'urdu' else ' '.join(current_chunk))
    
    return chunks

def create_chunks(text, strategy, language):
    """Create chunks using specified strategy."""
    if not text:
        return []
    
    config = CHUNK_CONFIGS[strategy]
    
    if strategy == 'fixed':
        chunks = create_fixed_chunks(text, config['size'], config['overlap'], language)
    elif strategy == 'sentence':
        chunks = create_sentence_chunks(text, config['max_size'], config['min_size'], language)
    else:
        chunks = create_paragraph_chunks(text, config['max_size'], config['min_size'], language)
    
    return chunks

def init_pinecone():
    """Initialize Pinecone connection."""
    load_dotenv()
    pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
    return pc.Index("medical-qa-768d"), pc.Index("medical-qa-384d")

def init_models():
    """Initialize all models."""
    return {
        name: SentenceTransformer(config['path'])
        for name, config in MODEL_CONFIGS.items()
    }

def process_document(pdf_path, language, models, index_768d, index_384d):
    """Process a single document with all strategies."""
    # Read PDF
    text = read_pdf(pdf_path, language)
    if not text:
        return []
    
    source_name = Path(pdf_path).name
    results = []

    for strategy in CHUNK_CONFIGS.keys():
        chunks = create_chunks(text, strategy, language)
        if not chunks:
            continue

        metadata_list = [{
            'text': chunk,
            'source': source_name,
            'language': language,
            'chunk_strategy': strategy,
            'chunk_index': idx,
            'chunk_size': len(chunk) if language.lower() == 'urdu' else len(chunk.split()),
            'processing_timestamp': datetime.now().isoformat()
        } for idx, chunk in enumerate(chunks)]

        for model_name, model in models.items():
            embeddings = model.encode(chunks)

            if model_name in ['mpnet-base', 'all-mpnet']:
                index = index_768d
            else:
                index = index_384d
            
            index.upsert(
                vectors=zip(
                    [f"{source_name}_{strategy}_{model_name}_{i}" for i in range(len(chunks))],
                    embeddings.tolist(),
                    metadata_list
                )
            )

    return results

def process_directory(data_dir):
    """Process all documents in directory."""
    # Initialize
    print("Initializing Pinecone and models...")
    index_768d, index_384d = init_pinecone()
    models = init_models()
    
    # Process all PDFs
    pdf_files = list(Path(data_dir).rglob("*.pdf"))
    print(f"\nFound {len(pdf_files)} PDF files to process")
    
    for pdf_file in pdf_files:
        language = "urdu" if "urdu_" in pdf_file.name.lower() else "english"
        print(f"\nProcessing {pdf_file.name} in {language}")
        process_document(str(pdf_file), language, models, index_768d, index_384d)

if __name__ == "__main__":
    import sys
    
    default_data_dir = r"C:\Users\abidb\OneDrive\Desktop\Multilingual Knowledge Base\scrapper\data\medlineplus"
    
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = default_data_dir
    
    if not os.path.isdir(data_dir):
        print(f"Error: {data_dir} is not a valid directory")
        sys.exit(1)
    
    process_directory(data_dir) 