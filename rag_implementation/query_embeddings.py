import os
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dotenv import load_dotenv
import numpy as np
from typing import List, Dict, Tuple
import json
from datetime import datetime
from pathlib import Path
import sys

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

def init_model(model_name: str):
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Model {model_name} not found. Available models: {list(MODEL_CONFIGS.keys())}")
    config = MODEL_CONFIGS[model_name]
    return SentenceTransformer(config['path']), config['dimension']

def init_pinecone() -> Tuple[any, any]:
    """Initialize Pinecone connection"""
    load_dotenv()
    
    api_key = os.getenv('PINECONE_API_KEY')
    index1_name = os.getenv('PINECONE_INDEX1')
    index2_name = os.getenv('PINECONE_INDEX2')
    
    pc = Pinecone(api_key=api_key)
    index_768d = pc.Index(index2_name)
    index_384d = pc.Index(index1_name)
    
    return index_768d, index_384d

def get_all_namespaces(index, language: str = None) -> List[str]:
    """Get all namespaces, optionally filtered by language"""
    try:
        stats = index.describe_index_stats()
        namespaces = list(stats.get('namespaces', {}).keys())
        if language:
            namespaces = [ns for ns in namespaces if f"/{language}/" in ns]
        return namespaces
    except:
        return []

def normalize_score(score: float) -> float:
    """Normalize the cosine similarity score to a 0-1 range"""
    return (score + 1) / 2

def preprocess_query(text: str, language: str) -> str:
    """Preprocess query based on language"""
    text = text.strip()
    if language == 'english':
        return ' '.join(text.lower().split())
    return text

def query_with_model(text: str, model_name: str, language: str, index, namespaces: List[str], top_k: int = 5, min_score: float = 0.5) -> List[Dict]:
    """Query using a specific model across given namespaces"""
    try:
        model, dimension = init_model(model_name)
        text = preprocess_query(text, language)
        embedding = model.encode([text], convert_to_tensor=True)
        vector = embedding.cpu().numpy()[0].tolist()
        
        all_matches = []
        for namespace in namespaces:
            try:
                results = index.query(
                    vector=vector,
                    top_k=top_k,
                    namespace=namespace,
                    include_metadata=True
                )
                
                for match in results['matches']:
                    normalized_score = normalize_score(match['score'])
                    if normalized_score >= min_score:
                        match_info = {
                            'score': normalized_score,
                            'text': match['metadata']['text'],
                            'source': match['metadata'].get('source', 'unknown'),
                            'model': model_name,
                            'namespace': namespace,
                            'chunk_strategy': namespace.split('/')[-1]
                        }
                        all_matches.append(match_info)
            except:
                continue
        
        return all_matches
    except:
        return []

def query_single(text: str, language: str, top_k: int = 5, min_score: float = 0.5) -> Dict:
    """
    Query across all available models and chunking strategies
    Returns results grouped by model and chunking strategy
    """
    index_768d, index_384d = init_pinecone()
    all_results = {model_name: [] for model_name in MODEL_CONFIGS.keys()}
    
    for model_name, config in MODEL_CONFIGS.items():
        index = index_768d if config['dimension'] == 768 else index_384d
        namespaces = get_all_namespaces(index, language)
        
        if not namespaces:
            continue
            
        matches = query_with_model(
            text=text,
            model_name=model_name,
            language=language,
            index=index,
            namespaces=namespaces,
            top_k=top_k,
            min_score=min_score
        )
        
        # Group results by chunking strategy
        strategy_results = {}
        for match in matches:
            strategy = match['chunk_strategy']
            if strategy not in strategy_results:
                strategy_results[strategy] = []
            strategy_results[strategy].append(match)
        
        # Sort results within each strategy
        for strategy in strategy_results:
            strategy_results[strategy].sort(key=lambda x: x['score'], reverse=True)
            strategy_results[strategy] = strategy_results[strategy][:top_k]
        
        all_results[model_name] = strategy_results
    
    return {
        'query': text,
        'language': language,
        'results': all_results
    }

def query_multi(queries: List[Dict], top_k: int = 5, min_score: float = 0.5) -> List[Dict]:
    """
    Process multiple queries across different languages
    
    queries: List of dicts with 'text' and 'language' keys
    Returns results for each query grouped by model and chunking strategy
    """
    results = []
    for query in queries:
        result = query_single(
            text=query['text'],
            language=query['language'],
            top_k=top_k,
            min_score=min_score
        )
        results.append(result)
    
    return results

def save_results(results: List[Dict], output_dir: str = None):
    """Save query results to a JSON file"""
    if output_dir is None:
        output_dir = Path(__file__).parent / 'results'
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = output_dir / f'query_results_{timestamp}.json'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    return output_file

if __name__ == "__main__":
    # Example usage
    queries = [
        {
            'text': 'What are the symptoms of COVID-19?',
            'language': 'english'
        },
        {
            'text': 'کورونا وائرس کی علامات کیا ہیں؟',
            'language': 'urdu'
        }
    ]
    
    results = query_multi(queries)
    save_results(results) 