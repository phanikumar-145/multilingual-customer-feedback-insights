import pandas as pd
from src.pipeline import process
from src.report_generator import report

def test_evidence_and_range():
    df=pd.DataFrame({'review_id':['a','b'], 'review_date':['2026-01-01','2026-01-03'], 'original_review':['bad broken product','great price']})
    pred,_,_,_=process(df); text,selected=report(pred,'2026-01-01','2026-01-01')
    assert len(selected)==1 and 'bad broken product' in text and 'Review ID `a`' in text
    assert 'great price' not in text and 'Total reviews:** 1' in text
