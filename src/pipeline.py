from src.preprocessing import clean_reviews
from src.language_detection import detect_language
from src.translation import translate
from src.sentiment_analysis import classify_sentiment
from src.topic_classification import classify_topic
from src.clustering import cluster_complaints
from utils.logger import logger

def process(frame, max_cluster=3000):
    df, removed, invalid = clean_reviews(frame)
    rows=[]
    for _, row in df.iterrows():
        try:
            code,lang=detect_language(row.cleaned_text); trans,status,error=translate(row.cleaned_text,code)
            label,conf,uncertain,backend=classify_sentiment(trans); topic,tc,topics,multi=classify_topic(trans)
            rows.append(dict(language_code=code,language_name=lang,translated_review=trans,translation_status=status,translation_error=error,analysis_text=trans,predicted_sentiment=label,sentiment_confidence=conf,sentiment_uncertain=uncertain,sentiment_backend=backend,predicted_topic=topic,topic_confidence=tc,all_topics=topics,multiple_topics=multi))
        except Exception as e:
            logger.exception('Review %s failed',row.review_id)
            rows.append(dict(language_code='unknown',language_name='Unknown',translated_review=row.cleaned_text,translation_status='failed',translation_error=str(e)[:250],analysis_text=row.cleaned_text,predicted_sentiment='Neutral',sentiment_confidence=0.,sentiment_uncertain=True,sentiment_backend='error',predicted_topic='Unknown',topic_confidence=0.,all_topics='',multiple_topics=False))
    import pandas as pd
    cols=['language_code','language_name','translated_review','translation_status','translation_error','analysis_text','predicted_sentiment','sentiment_confidence','sentiment_uncertain','sentiment_backend','predicted_topic','topic_confidence','all_topics','multiple_topics']
    df=pd.concat([df.reset_index(drop=True),pd.DataFrame(rows,columns=cols)],axis=1)
    if (df.predicted_sentiment=='Negative').sum()>max_cluster:
        df['cluster_id']=-1; df['cluster_description']='Skipped: too many complaints'; df['embedding_backend']='not used'; stats={'silhouette':None,'backend':'skipped for memory safety'}
    else: df,stats=cluster_complaints(df)
    return df,removed,invalid,stats
