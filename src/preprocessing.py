import pandas as pd
from utils.logger import logger

def clean_reviews(frame):
    if 'original_review' not in frame: raise ValueError('Required column missing: original_review')
    df = frame.copy().reset_index(drop=True)
    df['_source_row'] = df.index + 2
    if 'review_id' not in df: df['review_id'] = ['row-' + str(i) for i in df['_source_row']]
    df['review_id'] = df['review_id'].fillna('').astype(str).str.strip()
    missing_id = df.review_id.eq('')
    df.loc[missing_id, 'review_id'] = 'row-' + df.loc[missing_id, '_source_row'].astype(str)
    # Original values remain intact; Unicode characters and punctuation are not removed.
    df['cleaned_text'] = df.original_review.fillna('').astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    empty = df.cleaned_text.eq('')
    duplicate = ~empty & df.cleaned_text.str.casefold().duplicated(keep='first')
    duplicate_id = ~empty & ~duplicate & df.review_id.duplicated(keep='first')
    df['removal_reason'] = ''
    df.loc[empty, 'removal_reason'] = 'empty_review'
    df.loc[duplicate, 'removal_reason'] = 'duplicate_review'
    df.loc[duplicate_id, 'removal_reason'] = 'duplicate_review_id'
    removed = df[df.removal_reason.ne('')].copy()
    kept = df[df.removal_reason.eq('')].drop(columns='removal_reason').copy()
    if 'review_date' not in kept: kept['review_date'] = None
    kept['parsed_date'] = pd.to_datetime(kept.review_date, errors='coerce', utc=True).dt.tz_convert(None)
    invalid = kept[kept.parsed_date.isna()][['_source_row','review_id','review_date']].copy()
    logger.info('Removed %d rows; %d records have invalid or missing dates', len(removed), len(invalid))
    return kept.reset_index(drop=True), removed, invalid
