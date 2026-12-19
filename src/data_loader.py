from pathlib import Path
import pandas as pd

def load_reviews(source, name=None):
    name = name or getattr(source, 'name', str(source))
    ext = Path(name).suffix.lower()
    if ext not in ('.csv', '.xlsx'): raise ValueError('Use a CSV or XLSX file.')
    try:
        df = pd.read_csv(source) if ext == '.csv' else pd.read_excel(source, engine='openpyxl')
    except Exception as exc: raise ValueError(f'Unable to read file: {exc}') from exc
    if 'original_review' not in df.columns: raise ValueError('Required column missing: original_review')
    if df.empty: raise ValueError('The file contains no review rows.')
    return df
