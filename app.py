from datetime import date, timedelta
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.data_loader import load_reviews
from src.pipeline import process
from src.report_generator import report
from src.evaluation import evaluate
from src.clustering import similar_complaints

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Feedback Insights',page_icon='💬',layout='wide')
st.title('💬 Multilingual Customer Feedback Insights')
st.caption('Explore customer feedback with transparent, evidence-backed analysis.')
section=st.sidebar.radio('Navigation',['Dashboard Overview','Upload Reviews','Feedback Analysis','Complaint Clustering','Weekly Reports','Model Evaluation','Limitations'])
if 'data' not in st.session_state:
    try:
        st.session_state.data,st.session_state.removed,st.session_state.invalid,st.session_state.cluster_stats=process(load_reviews(ROOT/'data/sample_reviews.csv'))
    except Exception as e: st.error(f'Could not load sample data: {e}'); st.stop()
df=st.session_state.data
st.sidebar.subheader('Filters')
langs=st.sidebar.multiselect('Language',sorted(df.language_name.dropna().unique()))
sents=st.sidebar.multiselect('Sentiment',['Positive','Negative','Neutral'])
topics=st.sidebar.multiselect('Topic',['Delivery','Price','Quality','Unknown'])
valid_dates=df.parsed_date.dropna()
if len(valid_dates):
    bounds=(valid_dates.min().date(),valid_dates.max().date())
    dates=st.sidebar.date_input('Date range',bounds)
else: dates=()
filtered=df.copy()
if langs: filtered=filtered[filtered.language_name.isin(langs)]
if sents: filtered=filtered[filtered.predicted_sentiment.isin(sents)]
if topics: filtered=filtered[filtered.predicted_topic.isin(topics)]
if isinstance(dates,(list,tuple)) and len(dates)==2:
    filtered=filtered[(filtered.parsed_date>=pd.Timestamp(dates[0])) & (filtered.parsed_date<pd.Timestamp(dates[1])+pd.Timedelta(days=1))]
st.sidebar.caption('Date filter excludes missing or invalid dates. Upload and evaluation are independent of filters.')
if section=='Dashboard Overview':
    cols=st.columns(4); cols[0].metric('Reviews',len(filtered))
    for col,label in zip(cols[1:],['Positive','Negative','Neutral']): col.metric(label,int(filtered.predicted_sentiment.eq(label).sum()))
    a,b=st.columns(2)
    for area,column,title in [(a,'language_name','Language distribution'),(b,'predicted_topic','Topic distribution')]:
        counts=filtered[column].value_counts().rename_axis(column).reset_index(name='count')
        if counts.empty: area.info('No reviews match the filters.')
        else: area.plotly_chart(px.bar(counts,x=column,y='count',title=title,color=column),use_container_width=True)
    st.caption(f"Clustering backend: {st.session_state.cluster_stats.get('backend')}. Predictions are estimates, not ground truth.")
elif section=='Upload Reviews':
    st.write('Upload a CSV or XLSX with **original_review**. Optional: review_id, customer_id, review_date (ISO format recommended).')
    up=st.file_uploader('Review file',type=['csv','xlsx'])
    if up:
        try:
            raw=load_reviews(up,up.name); st.dataframe(raw.head(20),use_container_width=True)
            if st.button('Process uploaded reviews',type='primary'):
                with st.spinner('Processing reviews…'):
                    st.session_state.data,st.session_state.removed,st.session_state.invalid,st.session_state.cluster_stats=process(raw)
                st.success('Processing complete. Use the navigation to explore the results.')
        except Exception as e: st.error(str(e))
    st.write('Removed rows and invalid dates from the current dataset:')
    st.dataframe(st.session_state.removed,use_container_width=True); st.dataframe(st.session_state.invalid,use_container_width=True)
    st.download_button('Download cleaning log',st.session_state.removed.to_csv(index=False).encode('utf-8-sig'),'removed_rows.csv','text/csv')
elif section=='Feedback Analysis':
    cols=['review_id','review_date','original_review','language_name','translated_review','translation_status','translation_error','predicted_sentiment','sentiment_confidence','sentiment_uncertain','predicted_topic','topic_confidence','all_topics','multiple_topics']
    st.dataframe(filtered[cols],use_container_width=True)
    st.download_button('Download predictions',filtered.to_csv(index=False).encode('utf-8-sig'),'predictions.csv','text/csv')
elif section=='Complaint Clustering':
    st.caption('Only predicted negative reviews are clustered. Outliers have ID -1. Descriptions are topic-based, not generated summaries.')
    g=filtered[(filtered.predicted_sentiment=='Negative') & (filtered.cluster_id>=0)].groupby(['cluster_id','cluster_description']).size().reset_index(name='complaint_count')
    st.dataframe(g,use_container_width=True); st.dataframe(filtered[filtered.predicted_sentiment=='Negative'][['cluster_id','cluster_description','review_id','language_name','original_review']],use_container_width=True)
    neg=filtered[filtered.predicted_sentiment=='Negative']
    if len(neg)>1 and len(neg)<=3000:
        rid=st.selectbox('Find similar complaints',neg.review_id.astype(str).tolist())
        if st.button('Find similar'): st.dataframe(similar_complaints(neg,rid)[['review_id','original_review','similarity']],use_container_width=True)
elif section=='Weekly Reports':
    st.caption('Reports use the active sidebar filters, then the period below. Invalid dates are excluded.')
    default_end=valid_dates.max().date() if len(valid_dates) else date.today()
    x,y=st.columns(2); start=x.date_input('Report start',default_end-timedelta(days=6)); end=y.date_input('Report end',default_end)
    if st.button('Generate report',type='primary'):
        try:
            content,records=report(filtered,start,end); st.session_state.report_content=content; st.session_state.report_evidence=records
        except Exception as e: st.error(str(e))
    if 'report_content' in st.session_state:
        st.markdown(st.session_state.report_content); st.download_button('Download Markdown',st.session_state.report_content.encode('utf-8'),'feedback_report.md','text/markdown')
        with st.expander('Supporting records'): st.dataframe(st.session_state.report_evidence[['review_id','original_review','language_name']],use_container_width=True)
elif section=='Model Evaluation':
    st.info('Synthetic, separately authored hand-labelled templates; not representative of production accuracy. No labels are used by prediction functions.')
    source=st.file_uploader('Optional labelled CSV or XLSX',type=['csv','xlsx'],key='eval')
    if st.button('Run evaluation'):
        try:
            test=load_reviews(source,source.name) if source else load_reviews(ROOT/'data/labelled_test_data.csv')
            with st.spinner('Evaluating…'): result,pred=evaluate(test)
            st.session_state.evaluation=(result,pred)
        except Exception as e: st.error(f'Evaluation failed: {e}')
    if 'evaluation' in st.session_state:
        results,pred=st.session_state.evaluation
        for name,actual,guess in [('language','actual_language','language_code'),('sentiment','actual_sentiment','predicted_sentiment'),('topic','actual_topic','predicted_topic')]:
            r=results[name]; st.subheader(name.title()); st.write({k:v for k,v in r.items() if k not in ('labels','confusion_matrix')})
            if r.get('samples'): st.dataframe(pd.DataFrame(r['confusion_matrix'],index=r['labels'],columns=r['labels']).rename_axis('Actual / Predicted'),use_container_width=True)
            st.write('Incorrect predictions'); st.dataframe(pred[pred[actual].notna() & (pred[actual]!=pred[guess])][['review_id','original_review',actual,guess]],use_container_width=True)
        st.write('Clustering:',results['clustering'])
        st.dataframe(pred[pred.cluster_id.ge(0)][['cluster_id','cluster_description','review_id','original_review']],use_container_width=True)
elif section=='Limitations':
    st.markdown('''- Default rules and character TF-IDF are lightweight baselines, not a multilingual semantic model; sarcasm, negation, typos and mixed-language text are difficult.
- Translation is unavailable by default; untranslated text is clearly marked and retained. Optional transformer models can fail to download or run slowly.
- Language detection is unreliable for short, mixed-language, transliterated or emoji-only text. Script detection can confuse related languages.
- Neutral is also the uncertain sentiment fallback; low-confidence scores are heuristics, not calibrated probabilities.
- Topic rules may miss implicit or multiple topics; the first highest-scoring topic is displayed.
- DBSCAN groups depend on threshold and representation; outliers are not forced into groups. Pairwise clustering is capped at 3,000 complaints.
- Invalid dates are retained but excluded from date-based reports. Duplicate text is removed globally, even when repeated by different customers.
- Reports contain source comments, which may include personal data. Review access, redaction and retention before deployment.
- Synthetic evaluation results do not establish real-world accuracy or fairness. Human review is essential.''')
