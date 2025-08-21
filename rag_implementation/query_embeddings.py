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

def get_selected_model_name() -> str:
    """Return the single model to use for querying, from env or default."""
    try:
        load_dotenv()
    except Exception:
        pass
    selected = os.getenv('SINGLE_QUERY_MODEL', 'minilm-l12')
    if selected not in MODEL_CONFIGS:
        selected = 'minilm-l12'
    return selected

def init_model(model_name: str):
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Model {model_name} not found. Available models: {list(MODEL_CONFIGS.keys())}")
    config = MODEL_CONFIGS[model_name]
    return SentenceTransformer(config['path']), config['dimension']

def init_pinecone() -> Tuple[any, any]:
    load_dotenv()
    api_key = os.getenv('PINECONE_API_KEY')
    index1_name = os.getenv('PINECONE_INDEX1')
    index2_name = os.getenv('PINECONE_INDEX2')
    pc = Pinecone(api_key=api_key)
    index_768d = pc.Index(index2_name)
    index_384d = pc.Index(index1_name)
    return index_768d, index_384d

def get_all_namespaces(index, language: str = None) -> List[str]:
    try:
        stats = index.describe_index_stats()
        namespaces = list(stats.get('namespaces', {}).keys())
        if language:
            namespaces = [ns for ns in namespaces if f"/{language}/" in ns]
        return namespaces
    except:
        return []

def normalize_score(score: float) -> float:
    return (score + 1) / 2

def preprocess_query(text: str, language: str) -> str:
    text = text.strip()
    if language == 'english':
        return ' '.join(text.lower().split())
    return text

def query_with_model(text: str, model_name: str, language: str, index, namespaces: List[str], top_k: int = 5, min_score: float = 0.5) -> List[Dict]:
    try:
        model, dimension = init_model(model_name)
        text = preprocess_query(text, language)
        embedding = model.encode([text], convert_to_tensor=True)
        vector = embedding.cpu().numpy()[0].tolist()
        
        all_matches = []
        for namespace in namespaces:
            try:
                query_top_k = min(top_k * 2, 20)
                results = index.query(
                    vector=vector,
                    top_k=query_top_k,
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
        
        all_matches.sort(key=lambda x: x['score'], reverse=True)
        return all_matches[:top_k]
    except:
        return []

def query_single(text: str, language: str, top_k: int = 5, min_score: float = 0.5) -> Dict:
    """Query embeddings and return results from all models."""
    try:
        print(f"\nQuerying with text: '{text}', language: {language}")
        top_k = min(max(1, top_k), 10)
        index_768d, index_384d = init_pinecone()
        all_results = {}

        # Use only a single selected model for querying
        selected_model_name = get_selected_model_name()
        selected_config = MODEL_CONFIGS[selected_model_name]
        print(f"\nUsing single query model: {selected_model_name}")

        index = index_768d if selected_config['dimension'] == 768 else index_384d
        namespaces = get_all_namespaces(index, language)

        if not namespaces:
            print(f"No namespaces found for {selected_model_name}")
        else:
            matches = query_with_model(
                text=text,
                model_name=selected_model_name,
                language=language,
                index=index,
                namespaces=namespaces,
                top_k=top_k,
                min_score=min_score
            )

            if not matches:
                print(f"No matches found for {selected_model_name}")
            else:
                # Group matches by strategy
                model_results = {}
                for match in matches:
                    strategy = match['chunk_strategy']
                    if strategy not in model_results:
                        model_results[strategy] = []
                    model_results[strategy].append(match)

                # Sort and limit results for each strategy
                for strategy in model_results:
                    model_results[strategy].sort(key=lambda x: x.get('score', 0), reverse=True)
                    model_results[strategy] = model_results[strategy][:top_k]

                if model_results:
                    all_results[selected_model_name] = model_results
        
        result = {
            'query': text,
            'language': language,
            'results': all_results
        }
        
        print(f"\nFound results for models: {list(all_results.keys())}")
        return result
        
    except Exception as e:
        print(f"Error in query_single: {str(e)}")
        import traceback
        print(traceback.format_exc())
        return {'query': text, 'language': language, 'results': {}}

def query_multi(queries: List[Dict], top_k: int = 5, min_score: float = 0.5) -> List[Dict]:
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
    queries = [
        {
            'text': "حمل کے دوران اضطراب کی بیماری کے بارے میں مجھے کیا جاننا چاہیے؟",
            'language': 'urdu'
        }
    ]

    results = query_multi(queries)
    output_path = save_results(results)
    print(f"Results saved to: {output_path}")
