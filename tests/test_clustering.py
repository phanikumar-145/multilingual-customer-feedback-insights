import pandas as pd
from src.clustering import cluster_complaints

def test_cluster_and_outlier():
    df=pd.DataFrame({'analysis_text':['delivery arrived late','delivery arrived very late','the item was broken in two'], 'predicted_sentiment':['Negative']*3,'predicted_topic':['Delivery','Delivery','Quality']})
    result,stats=cluster_complaints(df)
    assert result.cluster_id.iloc[0]==result.cluster_id.iloc[1]>=0
    assert result.cluster_id.iloc[2]==-1
    assert stats['backend']

def test_small():
    result,_=cluster_complaints(pd.DataFrame({'analysis_text':['bad'], 'predicted_sentiment':['Negative'],'predicted_topic':['Quality']}))
    assert result.cluster_id.iloc[0]==-1
