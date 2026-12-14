import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import text_hash
print(text_hash("Hi"), text_hash("Hello there"), text_hash("What is the capital of France?"))