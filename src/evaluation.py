import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from src.data_loader import load_reviews
from src.pipeline import process

def evaluate(frame):
    required=['actual_language','actual_sentiment','actual_topic']
    missing=[x for x in required if x not in frame]
    if missing: raise ValueError('Missing evaluation labels: '+', '.join(missing))
    pred, removed, invalid, cluster=process(frame)
    results={}
    for title,actual,predicted in [('language','actual_language','language_code'),('sentiment','actual_sentiment','predicted_sentiment'),('topic','actual_topic','predicted_topic')]:
        valid=pred[actual].notna() & pred[actual].astype(str).str.strip().ne('')
        sub=pred[valid]; y=sub[actual].astype(str); p=sub[predicted].astype(str)
        if not len(sub): results[title]={'samples':0,'correct':0}; continue
        precision,recall,f1,_=precision_recall_fscore_support(y,p,average='macro',zero_division=0)
        labels=sorted(set(y)|set(p)); results[title]={'samples':len(y),'correct':int((y==p).sum()),'accuracy':float(accuracy_score(y,p)),'precision_macro':float(precision),'recall_macro':float(recall),'f1_macro':float(f1),'labels':labels,'confusion_matrix':confusion_matrix(y,p,labels=labels).tolist()}
    results['clustering']=cluster; results['cleaning']={'removed':len(removed),'invalid_dates':len(invalid)}
    results['dataset_note']='Synthetic, hand-labelled templates; not an estimate of real-world accuracy.'
    return results,pred

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='data/labelled_test_data.csv'); p.add_argument('--output',default='outputs'); args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    result,pred=evaluate(load_reviews(args.input)); (out/'evaluation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    pred.to_csv(out/'evaluation_predictions.csv',index=False)
    wrong=(pred.actual_language!=pred.language_code)|(pred.actual_sentiment!=pred.predicted_sentiment)|(pred.actual_topic!=pred.predicted_topic)
    pred[wrong].to_csv(out/'incorrect_predictions.csv',index=False)
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
