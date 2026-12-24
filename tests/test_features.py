import pytest

from src.feature_extraction import FEATURE_NAMES, extract_url_features, features_frame, validate_url


def test_extracts_features_in_canonical_order():
    url = "https://login.verify.example.co.uk/account?next=https%3A%2F%2Fother.example"
    features = extract_url_features(url)

    assert tuple(features) == FEATURE_NAMES
    assert features["uses_https"] == 1
    assert features["subdomain_count"] == 2
    assert features["suspicious_keyword_count"] >= 2
    assert features["redirect_pattern_count"] == 1
    assert tuple(features_frame(url).columns) == FEATURE_NAMES


def test_detects_ip_address_and_rejects_unsafe_url_forms():
    assert extract_url_features("http://192.0.2.10/login")["has_ip_address"] == 1
    for url in (
        "javascript:alert(1)",
        "https://user:pass@example.com",
        "https://bad host/",
        "https://example.com/redirect\\@elsewhere",
    ):
        with pytest.raises(ValueError):
            validate_url(url)


def test_rejects_non_http_and_oversized_input():
    with pytest.raises(ValueError):
        validate_url("ftp://example.com")
    with pytest.raises(ValueError):
        validate_url(f"https://example.com/{'a' * 2048}")
