"""Safe, local-only extraction of lexical URL features."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import parse_qsl, urlsplit

import pandas as pd

FEATURE_NAMES = (
    "url_length",
    "domain_length",
    "dot_count",
    "hyphen_count",
    "special_character_count",
    "has_ip_address",
    "uses_https",
    "subdomain_count",
    "suspicious_keyword_count",
    "has_at_symbol",
    "redirect_pattern_count",
    "has_suspicious_tld",
)

SUSPICIOUS_KEYWORDS = (
    "account",
    "authenticate",
    "banking",
    "confirm",
    "login",
    "password",
    "secure",
    "signin",
    "update",
    "verify",
)
SUSPICIOUS_TLDS = frozenset(
    {"zip", "mov", "click", "country", "gq", "kim", "link", "loan", "men", "party", "work"}
)
MULTI_LABEL_SUFFIXES = frozenset(
    {"ac.uk", "co.jp", "co.nz", "co.uk", "com.au", "com.br", "com.cn", "com.sg", "org.uk"}
)
REDIRECT_KEYS = frozenset(
    {"continue", "dest", "destination", "next", "redirect", "redirect_url", "return", "url"}
)
_DOMAIN_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.IGNORECASE)
_MAX_URL_LENGTH = 2048


def validate_url(value: str) -> str:
    """Validate an absolute HTTP(S) URL without making a network request."""
    if not isinstance(value, str):
        raise ValueError("Enter a URL as text.")
    candidate = value.strip()
    if not candidate or len(candidate) > _MAX_URL_LENGTH:
        raise ValueError(f"Enter a URL between 1 and {_MAX_URL_LENGTH} characters.")
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in candidate):
        raise ValueError("The URL contains whitespace or control characters.")
    if "\\" in candidate:
        raise ValueError("Backslashes are not accepted in URLs.")

    try:
        parsed = urlsplit(candidate)
        hostname = parsed.hostname
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("The URL is malformed.") from exc

    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc or not hostname:
        raise ValueError("Enter a complete URL beginning with http:// or https://.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs containing embedded credentials are not accepted.")

    try:
        ascii_host = hostname.rstrip(".").encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError("The URL has an invalid hostname.") from exc

    try:
        ipaddress.ip_address(ascii_host.strip("[]"))
    except ValueError:
        if not ascii_host or len(ascii_host) > 253:
            raise ValueError("The URL has an invalid hostname.")
        labels = ascii_host.split(".")
        if any(not _DOMAIN_LABEL.fullmatch(label) for label in labels):
            raise ValueError("The URL has an invalid hostname.")

    return candidate


def extract_url_features(value: str) -> dict[str, int]:
    """Return a stable, ordered set of numeric lexical features for one URL."""
    url = validate_url(value)
    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").rstrip(".").lower()

    try:
        ipaddress.ip_address(hostname.strip("[]"))
        has_ip = 1
    except ValueError:
        has_ip = 0

    labels = hostname.split(".") if hostname and not has_ip else []
    keyword_count = sum(keyword in url.lower() for keyword in SUSPICIOUS_KEYWORDS)
    redirect_count = sum(
        1
        for key, parameter_value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() in REDIRECT_KEYS
        and (parameter_value.lower().startswith(("http://", "https://", "//")) or "://" in parameter_value)
    )
    redirect_count += max(0, url.count("//") - 1)
    tld = labels[-1] if labels else ""
    suffix_length = 2 if len(labels) >= 2 and ".".join(labels[-2:]) in MULTI_LABEL_SUFFIXES else 1
    special_character_count = sum(
        character in "@-_.~:/?#[\\]%+=&,!;*$"
        for character in url
    )

    return {
        "url_length": len(url),
        "domain_length": len(hostname),
        "dot_count": hostname.count("."),
        "hyphen_count": hostname.count("-"),
        "special_character_count": special_character_count,
        "has_ip_address": has_ip,
        "uses_https": int(parsed.scheme.lower() == "https"),
        "subdomain_count": max(0, len(labels) - suffix_length - 1) if labels else 0,
        "suspicious_keyword_count": keyword_count,
        "has_at_symbol": int("@" in url),
        "redirect_pattern_count": redirect_count,
        "has_suspicious_tld": int(tld in SUSPICIOUS_TLDS),
    }


def features_frame(value: str) -> pd.DataFrame:
    """Return features as one DataFrame row in the model's canonical order."""
    features = extract_url_features(value)
    return pd.DataFrame([[features[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)
