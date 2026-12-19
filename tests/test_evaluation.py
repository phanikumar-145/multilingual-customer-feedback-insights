import pandas as pd
from src.evaluation import evaluate

def test_no_label_leakage():
    data=pd.DataFrame({'review_id':['x'], 'review_date':['2026-01-01'], 'original_review':['The product is bad and broken'], 'actual_language':['en'], 'actual_sentiment':['Positive'], 'actual_topic':['Price']})
    result,p=evaluate(data)
    assert p.predicted_sentiment.iloc[0]=='Negative'
    assert result['sentiment']['samples']==1 and result['sentiment']['correct']==0
    assert len(result['topic']['confusion_matrix'])==2
