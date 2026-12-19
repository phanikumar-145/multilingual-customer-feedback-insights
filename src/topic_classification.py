import re
from functools import lru_cache
from utils.config import number, setting

@lru_cache(maxsize=1)
def _model():
    from transformers import pipeline
    return pipeline("zero-shot-classification", model="valhalla/distilbart-mnli-12-1", model_kwargs={"local_files_only":setting("ALLOW_MODEL_DOWNLOAD","0") != "1"})
WORDS={'Delivery':['delivery','delivered','shipping','shipment','courier','package arrived','arrived','late','delay','డెలివరీ','చేరింది','డెలివరీలో','डिलीवरी','पहुंचा','पहुंची'], 'Price':['price','cost','expensive','cheap','discount','refund','affordable','overpriced','ధర','ఖరీదు','ధరలు','कीमत','महंगा','सस्ता','मूल्य'], 'Quality':['quality','product','material','broken','defective','damage','damaged','item','నాణ్యత','వస్తువు','పాడై','सामान','गुणवत्ता','टूटा','खराब']}
def classify_topic(text):
    text=str(text).lower(); scores={}
    if setting('MODEL_BACKEND','rules') == 'transformers':
        try:
            result = _model()(text[:2000], candidate_labels=['Delivery','Price','Quality'], multi_label=True)
            pairs = sorted(zip(result['labels'],result['scores']), key=lambda x:x[1], reverse=True)
            selected = [name for name,score in pairs if score >= number('TOPIC_THRESHOLD',.20)]
            return (pairs[0][0] if selected else 'Unknown', float(pairs[0][1]), ', '.join(selected), len(selected)>1)
        except Exception: pass
    for topic, words in WORDS.items():
        scores[topic]=sum(bool(re.search(r'(?<!\w)'+re.escape(word)+r'(?!\w)',text)) for word in words)
    ranked=sorted(scores, key=scores.get, reverse=True); total=sum(scores.values())
    confidence = scores[ranked[0]] / total if total else 0.0
    found=[x for x in ranked if scores[x]>0]
    return (ranked[0] if total and confidence >= number('TOPIC_THRESHOLD',.20) else 'Unknown',confidence, ', '.join(found),len(found)>1)
