import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # app.py loads logging.conf from the working directory
# medphunc reads its PACS config at import time; never use a real one in tests
os.environ['MEDPHUNC-PACSCONFIG'] = str(ROOT / 'configs' / 'aeinfo.json.sample')
