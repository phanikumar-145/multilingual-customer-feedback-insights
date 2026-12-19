from functools import lru_cache
from sklearn.feature_extraction.text import TfidfVectorizer
from utils.config import setting
@lru_cache(maxsize=1)
def sentence_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', local_files_only=setting('ALLOW_MODEL_DOWNLOAD','0') != '1')
def embed(texts):
    if setting('MODEL_BACKEND','rules') == 'transformers':
        try: return sentence_model().encode(texts, normalize_embeddings=True), 'sentence-transformers'
        except Exception: pass
    return TfidfVectorizer(ngram_range=(1,2), analyzer='char', min_df=1).fit_transform(texts), 'character TF-IDF'
