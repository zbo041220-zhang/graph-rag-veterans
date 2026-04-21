import sys
import os
import urllib.request

sys.path.append("..")

from config import config
from langchain_huggingface import HuggingFaceEmbeddings

def test_mirror(url, timeout=5):
    try:
        req = urllib.request.Request(url, method='HEAD')
        req.add_header('User-Agent', 'Mozilla/5.0')
        response = urllib.request.urlopen(req, timeout=timeout)
        return response.status == 200
    except:
        return False

def get_embeddings():
    print(f"Loading embedding model: {config.EMBEDDING_MODEL_NAME}")
    
    mirrors = config.HF_MIRRORS
    
    if os.getenv("HF_ENDPOINT"):
        mirrors.insert(0, os.getenv("HF_ENDPOINT"))
    
    for i, mirror in enumerate(mirrors):
        print(f"\nTrying mirror {i+1}/{len(mirrors)}: {mirror}")
        
        os.environ["HF_ENDPOINT"] = mirror
        
        if not test_mirror(mirror):
            print(f"  [SKIP] Mirror not accessible")
            continue
        
        print(f"  [OK] Mirror is accessible")
        print(f"  Loading model from this mirror...")
        
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name=config.EMBEDDING_MODEL_NAME,
                model_kwargs=config.EMBEDDING_MODEL_KWARGS,
                encode_kwargs=config.ENCODE_KWARGS,
            )
            print(f"  [SUCCESS] Model loaded successfully!")
            return embeddings
            
        except Exception as e:
            print(f"  [FAIL] Error: {str(e)[:100]}")
            continue
    
    print("\nAll mirrors failed! Trying fallback model...")
    
    fallback_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=fallback_model,
            model_kwargs=config.EMBEDDING_MODEL_KWARGS,
            encode_kwargs=config.ENCODE_KWARGS,
        )
        print(f"[OK] Fallback model {fallback_model} loaded!")
        return embeddings
        
    except Exception as e:
        print(f"[FAIL] All attempts failed: {e}")
        raise Exception("Cannot load any embedding model")

if __name__ == "__main__":
    embeddings = get_embeddings()
    test_text = "This is a test text"
    result = embeddings.embed_query(test_text)
    print(f"Test successful! Vector dimension: {len(result)}")
