import os
from pathlib import Path
import PyPDF2
import re
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dotenv import load_dotenv
import numpy as np
import json
import time
from datetime import datetime
import logging
import sys

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)

BATCH_SIZE = 100
MAX_RETRIES = 3
RETRY_DELAY = 2

CHUNK_CONFIGS = {
    'fixed': {'size': 200, 'overlap': 20},
    'sentence': {'max_size': 200, 'min_size': 50},
    'paragraph': {'max_size': 300, 'min_size': 100}
}

# Model configurations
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

def get_namespace(model_name: str, language: str, chunk_strategy: str) -> str:
    return f"{model_name}/{language}/{chunk_strategy}"

def init_pinecone():
    load_dotenv()
    
    api_key = os.getenv('PINECONE_API_KEY')
    index1_name = os.getenv('PINECONE_INDEX1')
    index2_name = os.getenv('PINECONE_INDEX2')
    
    if not all([api_key, index1_name, index2_name]):
        raise ValueError("Missing Pinecone environment variables")
    
    pc = Pinecone(api_key=api_key)
    
    index_768d = pc.Index(index2_name)
    index_384d = pc.Index(index1_name)
    
    try:
        stats_768d = index_768d.describe_index_stats()
        stats_384d = index_384d.describe_index_stats()
        logger.info(f"768d index namespaces: {stats_768d.get('namespaces', {}).keys()}")
        logger.info(f"384d index namespaces: {stats_384d.get('namespaces', {}).keys()}")
    except Exception as e:
        logger.warning(f"Could not fetch namespace stats: {e}")
    
    return index_768d, index_384d

def init_models():
    models = {}
    for name, config in MODEL_CONFIGS.items():
        try:
            logger.info(f"Loading model: {name} from {config['path']}")
            model = SentenceTransformer(config['path'])
            models[name] = {
                'model': model,
                'dimension': config['dimension']
            }
            logger.info(f"Successfully loaded model: {name}")
        except Exception as e:
            logger.error(f"Failed to load model {name}: {str(e)}")
    return models

def read_pdf(pdf_path):
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = ' '.join(page.extract_text() for page in reader.pages)
            return text.strip()
    except:
        return None

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\u0600-\u06FF.!?।؟]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def create_fixed_chunks(text: str, size: int, overlap: int) -> list:
    words = text.split()
    return [
        ' '.join(words[i:i + size])
        for i in range(0, len(words), size - overlap)
        if len(words[i:i + size]) >= size // 2
    ]

def create_sentence_chunks(text: str, max_size: int, min_size: int) -> list:
    sentences = re.split(r'(?<=[.!?।؟])\s+', text)
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        words = len(sentence.split())
        if current_length + words > max_size and current_chunk:
            if current_length >= min_size:
                chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_length = words
        else:
            current_chunk.append(sentence)
            current_length += words
    
    if current_chunk and current_length >= min_size:
        chunks.append(' '.join(current_chunk))
    
    return chunks

def create_paragraph_chunks(text: str, max_size: int, min_size: int) -> list:
    paragraphs = re.split(r'\n\s*\n|\s{2,}', text)
    chunks = []
    current_chunk = []
    current_length = 0
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        
        words = len(para.split())
        if current_length + words > max_size and current_chunk:
            if current_length >= min_size:
                chunks.append(' '.join(current_chunk))
            current_chunk = [para]
            current_length = words
        else:
            current_chunk.append(para)
            current_length += words
    
    if current_chunk and current_length >= min_size:
        chunks.append(' '.join(current_chunk))
    
    return chunks

def create_chunks(text: str, strategy: str) -> list:
    if not text:
        return []
    
    chunk_funcs = {
        'fixed': lambda: create_fixed_chunks(
            text,
            CHUNK_CONFIGS['fixed']['size'],
            CHUNK_CONFIGS['fixed']['overlap']
        ),
        'sentence': lambda: create_sentence_chunks(
            text,
            CHUNK_CONFIGS['sentence']['max_size'],
            CHUNK_CONFIGS['sentence']['min_size']
        ),
        'paragraph': lambda: create_paragraph_chunks(
            text,
            CHUNK_CONFIGS['paragraph']['max_size'],
            CHUNK_CONFIGS['paragraph']['min_size']
        )
    }
    
    chunks = chunk_funcs.get(strategy, lambda: [])()
    logger.info(f"Created {len(chunks)} chunks using {strategy} strategy")
    return chunks

def create_embeddings(chunks: list, model_info: dict) -> np.ndarray:
    if not chunks:
        return None
    try:
        embeddings = model_info['model'].encode(
            chunks,
            convert_to_tensor=True,
            show_progress_bar=False
        )
        return embeddings.cpu().numpy()
    except Exception as e:
        logger.error(f"Error creating embeddings: {str(e)}")
        return None

def store_vectors(vectors: list, index, namespace: str) -> int:
    if not vectors or len(vectors[0][1]) not in [384, 768]:
        return 0
    
    total_stored = 0
    for i in range(0, len(vectors), BATCH_SIZE):
        batch = vectors[i:i + BATCH_SIZE]
        for attempt in range(MAX_RETRIES):
            try:
                index.upsert(vectors=batch, namespace=namespace)
                total_stored += len(batch)
                logger.info(f"Stored batch in {namespace}")
                break
            except:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY ** (attempt + 1))
    
    return total_stored

def process_document(pdf_path: str, language: str, models: dict, index_768d, index_384d) -> list:
    results = []
    text = read_pdf(pdf_path)
    if not text:
        return results
    
    text = clean_text(text)
    if not text:
        return results
    
    for model_name, model_info in models.items():
        logger.info(f"Processing with {model_name}")
        
        for strategy in CHUNK_CONFIGS.keys():
            logger.info(f"Using strategy: {strategy}")
            chunks = create_chunks(text, strategy)
            if not chunks:
                logger.warning(f"No chunks created for {model_name} with {strategy}")
                continue
            
            logger.info(f"Created {len(chunks)} chunks, attempting to create embeddings with {model_name}")
            embeddings = create_embeddings(chunks, model_info)
            if embeddings is None:
                logger.error(f"Failed to create embeddings for {model_name}")
                continue
            
            logger.info(f"Successfully created embeddings with shape: {embeddings.shape}")
            timestamp = datetime.now().isoformat()
            vectors = [
                (
                    f"{pdf_path.name}_{timestamp}_{strategy}_{i}",
                    embedding.tolist(),
                    {
                        'text': chunk,
                        'source': pdf_path.name,
                        'timestamp': timestamp,
                        'model': model_name,
                        'language': language,
                        'chunk_strategy': strategy,
                        'chunk_index': i,
                        'chunk_size': len(chunk.split())
                    }
                )
                for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
            ]
            
            namespace = get_namespace(model_name, language, strategy)
            index = index_768d if model_info['dimension'] == 768 else index_384d
            logger.info(f"Attempting to store vectors in {namespace} using {'768d' if model_info['dimension'] == 768 else '384d'} index")
            stored = store_vectors(vectors, index, namespace)
            
            if stored > 0:
                results.append({
                    'file': pdf_path.name,
                    'language': language,
                    'model': model_name,
                    'chunk_strategy': strategy,
                    'dimension': model_info['dimension'],
                    'chunks': len(chunks),
                    'stored': stored,
                    'namespace': namespace,
                    'avg_chunk_size': sum(len(c.split()) for c in chunks) / len(chunks)
                })
            else:
                logger.error(f"Failed to store any vectors for {model_name} with {strategy}")
    
    return results

def process_directory(data_dir: str, output_dir: str):
    index_768d, index_384d = init_pinecone()
    models = init_models()
    
    all_results = []
    data_dir = Path(data_dir)
    
    for language in ['english', 'urdu']:
        pdf_dir = data_dir / language
        if not pdf_dir.exists():
            continue
        
        for pdf_file in pdf_dir.glob('*.pdf'):
            logger.info(f"Processing {pdf_file}")
            results = process_document(
                pdf_file, 
                language, 
                models, 
                index_768d, 
                index_384d
            )
            all_results.extend(results)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = Path(output_dir) / f'processing_results_{timestamp}.json'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Results saved to {output_file}")

def main():
    script_dir = Path(__file__).parent.parent
    data_dir = script_dir / "scrapper" / "data" / "medlineplus"
    results_dir = script_dir / "rag_implementation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    process_directory(data_dir, results_dir)

if __name__ == "__main__":
    main() 