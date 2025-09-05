"""
Text processing and utility functions for the chatbot backend.
"""

from typing import List

def chunk_text(text: str, size: int = 800, overlap: int = 120) -> List[str]:
    chunks, i = [],0
    step = max(1, size-overlap)
    while i < len(text):
        chunks.append(text[i:i+size])
        i += step
    return chunks