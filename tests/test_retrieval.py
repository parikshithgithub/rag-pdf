"""
Smoke tests for hybrid retrieval fusion logic -- no index, PDFs, or API key
needed, since these test pure functions/algorithms in isolation.
"""

from src.retrieval import HybridRetriever


def test_reciprocal_rank_fusion_prefers_items_ranked_high_in_both_lists():
    bm25_ranked = [2, 0, 1, 3]
    vector_ranked = [0, 2, 3, 1]
    fused = HybridRetriever._reciprocal_rank_fusion([bm25_ranked, vector_ranked])
    # item 0 and 2 both rank in the top-2 of both lists -> should lead the fusion
    assert fused[0] in {0, 2}
    assert set(fused) == {0, 1, 2, 3}


def test_reciprocal_rank_fusion_handles_disjoint_lists():
    fused = HybridRetriever._reciprocal_rank_fusion([[0, 1], [2, 3]])
    assert set(fused) == {0, 1, 2, 3}
