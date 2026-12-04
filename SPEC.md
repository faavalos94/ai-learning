# Spec: Fix race condition in rank_chunks

## Problem
rank_chunks in rag_embed.py stores scores on the shared chunk dictionaries (chunk["score"] = ...).
In api.py, all requests share one chunks list, so concurrent requests can overwrite each other's
scores mid-sort and return the wrong sections.

## Requirements
- rank_chunks must not modify the chunks list or any chunk dictionary.
- Compute scores in a local variable, then sort by them.
- Keep the same function signature, rank_chunks(query_vector, chunks, k=2), and return the top k chunk dictionaries, best first.
- retrieve must still print every section's score, highest first. Update it to get the scores without reading chunk["score"].
- Remove any other code that reads chunk["score"].

## Tests
- Add test_rag_embed.py with pytest tests that use small fake vectors (no API calls):
  - Three chunks with embeddings [1, 0], [0, 1], [0.7, 0.7], and query vector [1, 0]:
    the order is [1, 0] first, then [0.7, 0.7], then [0, 1].
  - k=2 returns exactly 2 chunks.
  - After calling rank_chunks, no chunk dictionary has a "score" key, and the chunks list is in its original order.

## Out of scope
- Don't change api.py, agent.py, eval files, or how embeddings are created.
- Don't add new packages.

## Done when
- `python -m pytest -v` passes, including the existing tests.
- `python eval_answers.py` scores the same as before this change.
