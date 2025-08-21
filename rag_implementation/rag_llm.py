import os
from pathlib import Path
import json
from datetime import datetime
import requests
from dotenv import load_dotenv
from query_embeddings import query_single
from cache_manager import CacheManager

class RAGSystem:
    def __init__(self):
        current_dir = Path(__file__).parent
        env_path = current_dir / '.env'
        
        load_dotenv(env_path)
        
        self.api_key = os.getenv('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
            
        self.api_base = "https://api.groq.com/openai/v1/chat/completions"
        self.model = "llama-3.1-8b-instant"
        self.cache_manager = CacheManager()
        
        self.results_dir = current_dir / 'results'
        self.results_dir.mkdir(exist_ok=True)

    def _get_relevant_context(self, query: str, language: str) -> list:
        """Get relevant context using query_embeddings."""
        print(f"\nGetting context for query: '{query}' in {language}")
        
        query_results = query_single(query, language)
        contexts = []
        
        if query_results and 'results' in query_results:
            print("\nProcessing results from models:")
            
            for model_name, model_results in query_results['results'].items():
                print(f"\n- Model: {model_name}")


                for strategy, matches in model_results.items():
                    print(f"  Strategy: {strategy}, Matches: {len(matches)}")
                    
                    for match in matches:
                        if match.get('score', 0) >= 0.3:
                            context = {
                                'text': match['text'],
                                'source': match['source'],
                                'score': match['score'],
                                'model': model_name,
                                'strategy': strategy
                            }
                            contexts.append(context)
                            print(f"    Added context with score {match['score']:.3f}")
        
        seen_texts = set()
        unique_contexts = []
        
        for ctx in sorted(contexts, key=lambda x: x['score'], reverse=True):
            text = ctx['text'].strip()
            if text and text not in seen_texts:
                seen_texts.add(text)
                unique_contexts.append(ctx)
                if len(unique_contexts) >= 5:
                    break
        
        print(f"\nFound {len(unique_contexts)} unique relevant contexts")
        return unique_contexts

    def _create_prompt(self, query: str, context: list, language: str) -> list:
        """Create prompt based on language and context."""
        if language.lower() == 'urdu':
            system_prompt = """آپ ایک مددگار طبی معاون ہیں۔ آپ کو:
1. صرف دی گئی معلومات استعمال کرنی ہیں
2. اگر معلومات دستیاب نہیں ہیں تو صاف بتائیں
3. معلومات کو منظم انداز میں پیش کریں
4. کوئی اضافی معلومات نہ دیں
5. اگر معلومات ویب سرچ سے آئی ہیں تو اس کا ذکر کریں"""
            
            if context:
                is_web = any(ctx.get('model') == 'web_search' for ctx in context)
                context_text = "\n\n".join([f"معلومات ({ctx['source']}): {ctx['text']}" for ctx in context])
                source_note = "یہ معلومات ویب سرچ سے حاصل کی گئی ہیں۔" if is_web else ""
                user_prompt = f"سوال: {query}\n\nدستیاب معلومات:\n{context_text}\n\n{source_note}\nبراہ کرم دستیاب معلومات کی بنیاد پر جواب دیں۔"
            else:
                user_prompt = f"سوال: {query}\n\nکوئی متعلقہ معلومات نہیں ملی۔"
        else:
            system_prompt = """You are a helpful medical assistant. Follow these rules:
1. ONLY use information from the provided context
2. If the information comes from web search, mention that
3. Present information in a structured manner
4. Cite the source of information (local documents or web)
5. Do not include any 'thinking' tags or meta-commentary"""
            
            if context:
                is_web = any(ctx.get('model') == 'web_search' for ctx in context)
                context_text = "\n\n".join([f"Information ({ctx['source']}): {ctx['text']}" for ctx in context])
                source_note = "\nNote: This information is from web search results." if is_web else ""
                user_prompt = f"Question: {query}\n\nAvailable Information:\n{context_text}\n{source_note}\n\nPlease provide a response based strictly on the available information."
            else:
                user_prompt = f"Question: {query}\n\nNo relevant information found."

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

    def _save_results(self, query: str, response: dict, language: str):
        """Save query results to a JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.results_dir / f"rag_results_{timestamp}.json"
        
        save_data = {
            "query": query,
            "language": language,
            "timestamp": timestamp,
            "success": response.get('success', False),
            "response": response.get('response', ''),
            "contexts": []
        }
        
        if response.get('context'):
            for ctx in response['context']:
                context_info = {
                    "text": ctx['text'],
                    "source": ctx['source'],
                    "score": ctx['score'],
                    "model": ctx['model'],
                    "strategy": ctx['strategy']
                }
                save_data["contexts"].append(context_info)
        
        print(f"\nSaving results to: {filename}")
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

    def _web_search(self, query: str, language: str) -> list:
        """Perform web search for medical information when no context is found."""
        try:
            print("\nPerforming web search as no context was found...")
            
            if language.lower() == 'urdu':
                search_query = f"{query} medical information طبی معلومات"
            else:
                search_query = f"{query} medical information health"
                
            search_results = self.web_search(
                search_term=search_query,
                explanation="Searching web for medical information as no context was found in local documents"
            )
            
            if search_results:
                web_contexts = []
                for result in search_results:
                    web_contexts.append({
                        'text': result['snippet'],
                        'source': f"Web: {result['url']}",
                        'score': 0.8,
                        'model': 'web_search',
                        'strategy': 'web'
                    })
                print(f"Found {len(web_contexts)} relevant web results")
                return web_contexts
            return []
        except Exception as e:
            print(f"Web search error: {str(e)}")
            return []

    def query(self, query: str, language: str = "english") -> dict:
        """Process a query and return response."""
        try:
            cached_result = self.cache_manager.get(query, language)
            if cached_result:
                print("\nFound response in cache")
                cached_result['success'] = True
                self._save_results(query, cached_result, language)
                return cached_result

            print("\nNo cached response found, processing query...")
            
            context = self._get_relevant_context(query, language)
            
            if not context:
                print("\nNo local context found, trying web search...")
                web_context = self._web_search(query, language)
                if web_context:
                    context = web_context
                    print("Using web search results as context")
            
            messages = self._create_prompt(query, context, language)
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 800
            }
            
            print("\nCalling LLM API...")
            response = requests.post(
                self.api_base,
                headers=headers,
                json=payload
            )
            
            if response.status_code == 200:
                llm_response = response.json()["choices"][0]["message"]["content"]
                
                self.cache_manager.set(query, language, llm_response, context)
                print("\nResponse cached successfully")
                
                result = {
                    "response": llm_response,
                    "context": context,
                    "success": True,
                    "cached": False,
                    "source_type": "web" if not self._get_relevant_context(query, language) else "local"
                }
                
                self._save_results(query, result, language)
                
                return result
            else:
                error_msg = f"API Error (Status {response.status_code}): {response.text}"
                result = {
                    "response": error_msg,
                    "context": context,
                    "success": False,
                    "cached": False
                }
                
                self._save_results(query, result, language)
                
                return result
                
        except Exception as e:
            result = {
                "response": f"Error: {str(e)}",
                "context": [],
                "success": False,
                "cached": False
            }
            
            self._save_results(query, result, language)
            
            return result

def main():
    try:
        rag = RAGSystem()
        
        # Test queries
        test_queries = [
            {
                "query": "What is monkeypox and what are its symptoms?",
                "language": "english"
            },
        ]
        
        for test in test_queries:
            print("\n" + "="*80)
            print(f"Testing {test['language']} query: {test['query']}")
            print("="*80)
            
            result = rag.query(test['query'], test['language'])
            
            # Print context details
            print("\nRetrieved Context:")
            print("-"*50)
            if result.get('context'):
                for i, ctx in enumerate(result['context'], 1):
                    print(f"\nContext {i}:")
                    print(f"Source: {ctx['source']}")
                    print(f"Model: {ctx['model']}")
                    print(f"Strategy: {ctx['strategy']}")
                    print(f"Relevance Score: {ctx['score']:.3f}")
                    print("Text:")
                    print("-"*30)
                    print(ctx['text'])
                    print("-"*30)
            else:
                print("No context found")
            
            # Print response
            print("\nLLM Response:")
            print("-"*50)
            print(result['response'])
            print("="*80)
            
    except Exception as e:
        print(f"Error in main: {str(e)}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    main() 