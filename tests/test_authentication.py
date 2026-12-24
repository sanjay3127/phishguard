import pytest

from src.authentication import hash_password, login_user, register_user, verify_password
from src.database import initialize_database


def test_password_hashing_and_registration_login(tmp_path):
    database = tmp_path / "users.sqlite3"
    initialize_database(database)

    password_hash = hash_password("a-long-test-password")
    assert password_hash != "a-long-test-password"
    assert verify_password("a-long-test-password", password_hash)
    assert not verify_password("wrong-password", password_hash)

    register_user(database, "alice_1", "alice@example.test", "a-long-test-password", "a-long-test-password")
    assert login_user(database, "ALICE_1", "a-long-test-password")["username"] == "alice_1"
    assert login_user(database, "alice_1", "wrong-password") is None


def test_registration_rejects_duplicates_and_mismatched_passwords(tmp_path):
    database = tmp_path / "users.sqlite3"
    initialize_database(database)
    register_user(database, "alice_1", "alice@example.test", "a-long-test-password", "a-long-test-password")

    with pytest.raises(ValueError, match="already registered"):
        register_user(database, "ALICE_1", "other@example.test", "another-long-password", "another-long-password")
    with pytest.raises(ValueError, match="do not match"):
        register_user(database, "bob_123", "bob@example.test", "a-long-test-password", "different-password")
