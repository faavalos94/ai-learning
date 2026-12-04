from rag_embed import rank_chunks

QUERY = [1, 0]


def make_chunks():
    return [
        {"title": "A", "text": "", "embedding": [1, 0]},
        {"title": "B", "text": "", "embedding": [0, 1]},
        {"title": "C", "text": "", "embedding": [0.7, 0.7]},
    ]


def test_ranks_best_first():
    ranked = rank_chunks(QUERY, make_chunks(), k=3)
    assert [c["embedding"] for c in ranked] == [[1, 0], [0.7, 0.7], [0, 1]]


def test_k_limits_results():
    assert len(rank_chunks(QUERY, make_chunks(), k=2)) == 2


def test_does_not_modify_chunks():
    chunks = make_chunks()
    rank_chunks(QUERY, chunks, k=3)
    assert all("score" not in c for c in chunks)
    assert [c["title"] for c in chunks] == ["A", "B", "C"]
