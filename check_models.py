# Quick check of both models: sends one short message to each and shows how long it took.
# Run with: python check_models.py
import time

import config
from agent.graph import create_backup_llm, create_llm, create_small_llm

print(f"Main model: {config.LLM_MODEL}")
start = time.time()
try:
    answer = create_llm().invoke("Reply with the single word: ready")
    print(f"  OK in {time.time() - start:.1f} s -> {answer.text.strip()}")
except Exception as error:
    print(f"  FAILED after {time.time() - start:.1f} s -> {type(error).__name__}: {error}")

print(f"Small model: {config.SMALL_LLM_MODEL} at {config.OLLAMA_BASE_URL}")
start = time.time()
try:
    answer = create_small_llm().invoke("Reply with the single word: ready")
    print(f"  OK in {time.time() - start:.1f} s -> {answer.text.strip()}")
except Exception as error:
    print(f"  FAILED after {time.time() - start:.1f} s -> {type(error).__name__}: {error}")

print(f"Backup model (used when Ollama is not running): {config.BACKUP_LLM_MODEL}")
start = time.time()
try:
    answer = create_backup_llm().invoke("Reply with the single word: ready")
    print(f"  OK in {time.time() - start:.1f} s -> {answer.text.strip()}")
except Exception as error:
    print(f"  FAILED after {time.time() - start:.1f} s -> {type(error).__name__}: {error}")
