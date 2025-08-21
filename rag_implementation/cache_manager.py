import sqlite3
import json
from datetime import datetime
import hashlib
import os
from pathlib import Path

class CacheManager:
    def __init__(self):
        self.cache_dir = Path(__file__).parent / 'cache'
        self.cache_dir.mkdir(exist_ok=True)
        
        # Set up database
        self.db_path = self.cache_dir / 'response_cache.db'
        self._init_db()

    def _init_db(self):
        """Initialize the SQLite database with proper schema."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS response_cache (
                query_hash TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                response TEXT NOT NULL,
                language TEXT NOT NULL,
                context TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()

    def _get_hash(self, query: str, language: str) -> str:
        """Generate a unique hash for the query and language combination."""
        key = f"{query}_{language}".lower()
        return hashlib.md5(key.encode('utf-8')).hexdigest()

    def get(self, query: str, language: str) -> dict:
        """
        Retrieve a cached response.
        
        Args:
            query (str): The query text
            language (str): The language of the query
            
        Returns:
            dict: The cached response data or None if not found
        """
        try:
            query_hash = self._get_hash(query, language)
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT response, context, timestamp 
                FROM response_cache 
                WHERE query_hash = ?
            ''', (query_hash,))
            
            result = cursor.fetchone()
            conn.close()
            
            if result:
                return {
                    'response': result[0],
                    'context': json.loads(result[1]) if result[1] else [],
                    'timestamp': result[2],
                    'cached': True
                }
            return None
            
        except Exception as e:
            print(f"Error retrieving from cache: {str(e)}")
            return None

    def set(self, query: str, language: str, response: str, context: list) -> bool:
        """
        Cache a response.
        
        Args:
            query (str): The query text
            language (str): The language of the query
            response (str): The response to cache
            context (list): The context used for the response
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            query_hash = self._get_hash(query, language)
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO response_cache 
                (query_hash, query, response, language, context, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                query_hash,
                query,
                response,
                language,
                json.dumps(context, ensure_ascii=False),
                datetime.now().isoformat()
            ))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            print(f"Error setting cache: {str(e)}")
            return False

    def clear(self) -> bool:
        """Clear all cached responses."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            cursor.execute('DELETE FROM response_cache')
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error clearing cache: {str(e)}")
            return False

    def get_all(self) -> list:
        """Get all cached responses."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT query, response, language, context, timestamp 
                FROM response_cache 
                ORDER BY timestamp DESC
            ''')
            
            results = cursor.fetchall()
            conn.close()
            
            return [{
                'query': row[0],
                'response': row[1],
                'language': row[2],
                'context': json.loads(row[3]) if row[3] else [],
                'timestamp': row[4]
            } for row in results]
            
        except Exception as e:
            print(f"Error getting all cached responses: {str(e)}")
            return []

if __name__ == "__main__":
    cache = CacheManager()
    
    # Test data
    test_query = "What are the symptoms of anxiety?"
    test_language = "english"
    test_response = "Anxiety symptoms include worry and restlessness."
    test_context = [{"text": "Sample context", "score": 0.8}]
    
    print("Testing cache operations...")
    
    success = cache.set(test_query, test_language, test_response, test_context)
    print(f"Cache set success: {success}")
    
    result = cache.get(test_query, test_language)
    if result:
        print(f"Retrieved from cache: {result['response']}")
        print(f"Cached context: {result['context']}")
        print(f"Timestamp: {result['timestamp']}")
    else:
        print("No cached result found")
    
    all_cached = cache.get_all()
    print(f"\nTotal cached entries: {len(all_cached)}")
    
    success = cache.clear()
    print(f"Cache cleared: {success}")
