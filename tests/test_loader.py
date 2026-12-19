from io import BytesIO
import pandas as pd
import pytest
from src.data_loader import load_reviews

def test_csv_and_excel():
    df=pd.DataFrame({'original_review':['good product']})
    assert len(load_reviews(BytesIO(df.to_csv(index=False).encode()),'a.csv'))==1
    buf=BytesIO(); df.to_excel(buf,index=False); buf.seek(0)
    assert len(load_reviews(buf,'a.xlsx'))==1

def test_bad_input():
    with pytest.raises(ValueError): load_reviews(BytesIO(b'hello\na'), 'a.csv')
    with pytest.raises(ValueError): load_reviews(BytesIO(b''),'a.csv')
    with pytest.raises(ValueError): load_reviews(BytesIO(b''),'a.pdf')
