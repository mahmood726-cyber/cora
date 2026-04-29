from cora.io.pairwise70_loader import list_review_ids


def test_list_review_ids_returns_at_least_100():
    ids = list_review_ids()
    assert len(ids) >= 100, f"expected >=100 review ids, got {len(ids)}"
    # Cochrane IDs are CDXXXXXX_pubN
    assert all(i.startswith("CD") and "_pub" in i for i in ids[:5])
