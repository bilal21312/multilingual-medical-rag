from flask import Flask, render_template, request, jsonify
from rag_llm import RAGSystem
from pathlib import Path
import os
import json

app = Flask(__name__)
try:
    rag = RAGSystem()
    print("RAG system initialized successfully")
except Exception as e:
    print(f"Error initializing RAG system: {str(e)}")
    raise

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/query', methods=['POST'])
def process_query():
    try:
        data = request.json
        query = data.get('query', '').strip()
        language = data.get('language', 'english').lower()

        if not query:
            return jsonify({
                'success': False,
                'response': 'Query cannot be empty',
                'cached': False,
                'sources': []
            })

        print(f"\nProcessing query: '{query}' in {language}")
        result = rag.query(query, language)

        sources = []
        if result.get('context'):
            for ctx in result['context']:
                source_info = {
                    'text': ctx['source'],
                    'score': round(ctx.get('score', 0), 3),
                    'model': ctx.get('model', 'unknown'),
                    'strategy': ctx.get('strategy', 'unknown'),
                    'type': 'web' if ctx.get('model') == 'web_search' else 'local'
                }
                sources.append(source_info)

        response = {
            'success': result.get('success', False),
            'response': result.get('response', ''),
            'cached': result.get('cached', False),
            'sources': sources,
            'source_type': result.get('source_type', 'local')
        }

        print(f"\nResponse details:")
        print(f"Success: {response['success']}")
        print(f"Cached: {response['cached']}")
        print(f"Sources found: {len(sources)}")

        return jsonify(response)

    except Exception as e:
        print(f"Error processing request: {str(e)}")
        return jsonify({
            'success': False,
            'response': f'Error processing request: {str(e)}',
            'cached': False,
            'sources': []
        })

@app.route('/clear-cache', methods=['POST'])
def clear_cache():
    """Clear the response cache."""
    try:
        rag.cache_manager.clear()
        return jsonify({
            'success': True,
            'message': 'Cache cleared successfully'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error clearing cache: {str(e)}'
        })

@app.route('/get-cached', methods=['GET'])
def get_cached():
    """Get all cached responses."""
    try:
        cached_responses = rag.cache_manager.get_all()
        return jsonify({
            'success': True,
            'cached_responses': cached_responses
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error retrieving cached responses: {str(e)}',
            'cached_responses': []
        })

@app.route('/health', methods=['GET'])
def health_check():
    """Check system health."""
    return jsonify({
        'status': 'healthy',
        'rag_system': 'initialized',
        'cache': bool(rag.cache_manager)
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
