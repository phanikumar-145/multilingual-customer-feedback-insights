import re
from langdetect import detect_langs, DetectorFactory
DetectorFactory.seed = 0
NAMES = {'en':'English','te':'Telugu','hi':'Hindi','ta':'Tamil','kn':'Kannada','ml':'Malayalam','bn':'Bengali','unknown':'Unknown'}
def detect_language(text):
    text = str(text).strip()
    if re.search('[\u0c00-\u0c7f]', text): return 'te', 'Telugu'
    if re.search('[\u0900-\u097f]', text): return 'hi', 'Hindi'
    for pattern, code in [('[\u0b80-\u0bff]','ta'),('[\u0c80-\u0cff]','kn'),('[\u0d00-\u0d7f]','ml'),('[\u0980-\u09ff]','bn')]:
        if re.search(pattern,text): return code,NAMES[code]
    if not re.search(r'[^\W\d_]',text, re.UNICODE) or len(text)<4: return 'unknown','Unknown'
    # Langdetect is unstable on very short Latin texts. Mark ambiguity rather than assert English.
    try:
        result = detect_langs(text)[0]
        code = result.lang if result.prob >= .70 else 'unknown'
        return code, NAMES.get(code, code.upper())
    except Exception: return 'unknown','Unknown'
