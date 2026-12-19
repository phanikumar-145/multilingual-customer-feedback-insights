from src.sentiment_analysis import classify_sentiment
from src.topic_classification import classify_topic

def test_labels():
    assert classify_sentiment('excellent quality')[0]=='Positive'
    assert classify_sentiment('bad broken item')[0]=='Negative'
    assert classify_sentiment('item is blue')[0]=='Neutral'
    assert classify_topic('late delivery')[0]=='Delivery'
    assert classify_topic('high price')[0]=='Price'
    assert classify_topic('broken product')[0]=='Quality'
    assert classify_topic('hello there')[0]=='Unknown'
    assert classify_topic('delivery price')[3]
