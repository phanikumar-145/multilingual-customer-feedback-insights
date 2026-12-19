import pandas as pd
from src.preprocessing import clean_reviews

def test_clean():
    df=pd.DataFrame({'original_review':['  మంచి   వస్తువు  ','మంచి వస్తువు',None,'Other'], 'review_date':['bad','2026-01-01',None,'2026-01-01']})
    clean,removed,invalid=clean_reviews(df)
    assert len(clean)==2 and len(removed)==2 and len(invalid)==1
    assert clean.iloc[0].original_review=='  మంచి   వస్తువు  '
    assert clean.iloc[0].cleaned_text=='మంచి వస్తువు'
