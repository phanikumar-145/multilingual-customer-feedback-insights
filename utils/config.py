import os
from dotenv import load_dotenv
load_dotenv()
def setting(name, default):
    return os.getenv(name, str(default))
def number(name, default):
    try: return float(setting(name, default))
    except ValueError: return default
