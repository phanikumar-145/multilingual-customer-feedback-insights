import re
from functools import lru_cache
from utils.config import setting, number
POS = ['good','great','excellent','love','happy','fast','quick','affordable','reasonable','perfect','wonderful','satisfied','nice','amazing','best','superb','బాగుంది','మంచి','వేగంగా','अच्छा','अच्छी','बढ़िया','तेज','शानदार']
NEG = ['bad','poor','late','delay','slow','broken','damage','damaged','defective','expensive','overpriced','costly','worst','terrible','disappointed','problem','faulty','rude','missing','cheap quality','లేటు','ఆలస్యం','పాడై','చెత్త','ఎక్కువ','ఖరీదు','खराब','देर','महंगा','टूटा','बेकार']
@lru_cache(maxsize=1)
def model():
    from transformers import pipeline
    return pipeline('sentiment-analysis', model='cardiffnlp/twitter-xlm-roberta-base-sentiment', model_kwargs={'local_files_only':setting('ALLOW_MODEL_DOWNLOAD','0') != '1'}, truncation=True)
def classify_sentiment(text):
    text = str(text).lower()
    if setting('MODEL_BACKEND','rules') == 'transformers':
        try:
            result = model()(text[:2000])[0]; label = result['label'].lower()
            label = {'label_0':'Negative','label_1':'Neutral','label_2':'Positive'}.get(label, label.capitalize())
            score = float(result['score'])
            return (label if score >= number('SENTIMENT_THRESHOLD',.45) else 'Neutral',score,score < number('SENTIMENT_THRESHOLD',.45),'transformers')
        except Exception: pass
    def count(words):
        return sum(bool(re.search(r'(?<!\w)'+re.escape(w)+r'(?!\w)',text)) for w in words)
    pos, neg = count(POS), count(NEG)
    label = 'Positive' if pos>neg else 'Negative' if neg>pos else 'Neutral'
    confidence = min(.9, .52 + .1*abs(pos-neg)) if pos != neg else .35
    uncertain = confidence < number('SENTIMENT_THRESHOLD',.45)
    return label if not uncertain else 'Neutral', confidence, uncertain, 'rules'
