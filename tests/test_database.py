from src.authentication import register_user
from src.database import (
    add_scan,
    clear_scan_history,
    delete_scan,
    get_scan_stats,
    initialize_database,
    list_scans,
)


def test_scan_history_is_account_scoped_and_deletable(tmp_path):
    database = tmp_path / "scans.sqlite3"
    initialize_database(database)
    alice = register_user(database, "alice_1", "alice@example.test", "a-long-test-password", "a-long-test-password")
    bob = register_user(database, "bob_123", "bob@example.test", "another-long-password", "another-long-password")
    safe_id = add_scan(database, alice, "https://example.test", "Safe", 0.91, "unit-test")
    add_scan(database, bob, "https://suspicious.example.test", "Phishing", 0.88, "unit-test")

    assert len(list_scans(database, alice)) == 1
    assert list_scans(database, alice)[0]["url"] == "https://example.test"
    assert get_scan_stats(database, alice) == {"total": 1, "safe": 1, "phishing": 0}
    assert delete_scan(database, bob, safe_id) is False
    assert delete_scan(database, alice, safe_id) is True
    assert clear_scan_history(database, bob) == 1
    assert list_scans(database, bob) == []
