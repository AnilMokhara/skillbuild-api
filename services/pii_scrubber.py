import re

PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"(?:\+?91[\s-]?)?[6-9]\d{9}\b"), "[PHONE_REDACTED]"),
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "[ID_REDACTED]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN_REDACTED]"),
    (re.compile(r"\b\d{2}[A-Z0-9]{2}[15][A-Z]\d{2}[A-Z0-9]{2}\b", re.IGNORECASE), "[ROLL_NO_REDACTED]"),
    (re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|gsk_[0-9A-Za-z]{20,}|sk-or-v1-[0-9A-Za-z]{20,}|sb_secret_[0-9A-Za-z\-_]{10,})\b"), "[SECRET_KEY_REDACTED]"),
]


def scrub_pii(text: str) -> str:
    cleaned = text
    for pattern, replacement in PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned
