"""The one prompt shared by data prep, training, the Ollama Modelfile and evaluation.

The fine-tuned model only works well when it is asked exactly the way it was trained,
so every script imports SYSTEM from here. If you change it, regenerate the pairs and
retrain, and update the SYSTEM line in the Modelfile to match.
"""

SYSTEM = (
    "Rewrite the draft below the way the author actually writes. "
    "Keep every fact, name, number, date and request. "
    "Reply with the rewritten message only."
)
