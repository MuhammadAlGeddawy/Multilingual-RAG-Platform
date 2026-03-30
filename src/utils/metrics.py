import functools
import hashlib

def semantic_cache(func):
    """
    Simple exact-match cache. 
    Mid-level tip: In a real production app, use Redis and a 
    similarity threshold on the query embedding instead of exact string matches.
    """
    cache = {}

    @functools.wraps(func)
    def wrapper(self, query, contexts):
        # Create a hash of query + first context ID for cache key
        # In src/utils/metrics.py
        context_hash = hashlib.md5("".join([c['content']['text'][:50] for c in contexts if isinstance(c, dict)]).encode()).hexdigest()
        cache_key = f"{query}_{context_hash}"
        
        if cache_key in cache:
            return cache[cache_key]
        
        result = func(self, query, contexts)
        cache[cache_key] = result
        return result
    return wrapper

