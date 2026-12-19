import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, pairwise_distances
from src.embeddings import embed
from utils.config import number

def cluster_complaints(df):
    result = df.copy(); result['cluster_id'] = -1; result['cluster_description'] = 'Not clustered'; result['embedding_backend']='not used'
    mask = result.predicted_sentiment.eq('Negative'); idx=result.index[mask]; texts=result.loc[idx,'analysis_text'].fillna('').astype(str).tolist()
    if len(texts)<2: return result, {'silhouette':None,'backend':'not used'}
    try:
        vectors, backend=embed(texts); distances=np.clip(pairwise_distances(vectors,metric='cosine'),0,2); np.fill_diagonal(distances,0)
        labels=DBSCAN(eps=1-number('CLUSTER_THRESHOLD',.48),min_samples=2,metric='precomputed').fit_predict(distances)
        result.loc[idx,'cluster_id']=labels; result.loc[idx,'embedding_backend']=backend
        for label in set(labels):
            members=idx[labels==label]
            if label < 0: desc='Unclustered / outlier'
            else:
                topics=result.loc[members,'predicted_topic'].value_counts(); desc=f'{topics.index[0]} complaints' if len(topics) else 'Complaints'
            result.loc[members,'cluster_description']=desc
        valid=labels>=0; unique=set(labels[valid]); silhouette=None
        if len(unique)>=2 and valid.sum()>len(unique): silhouette=float(silhouette_score(distances[np.ix_(valid,valid)],labels[valid],metric='precomputed'))
        return result, {'silhouette':silhouette,'backend':backend}
    except (ValueError, MemoryError) as e:
        return result, {'silhouette':None,'backend':'failed','error':str(e)}

def similar_complaints(df, review_id, limit=5):
    subset=df[df.predicted_sentiment.eq('Negative')].copy().reset_index(drop=True)
    matches=subset.index[subset.review_id.astype(str)==str(review_id)].tolist()
    if not matches or len(subset)<2: return subset.iloc[0:0]
    vectors,_=embed(subset.analysis_text.astype(str).tolist()); distances=pairwise_distances(vectors,metric='cosine')[matches[0]]
    subset['similarity']=1-distances; return subset.drop(index=matches[0]).sort_values('similarity',ascending=False).head(limit)
