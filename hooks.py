"""Block residual personal data before passing external text downstream."""

import re
from contextlib import contextmanager
from contextvars import ContextVar

from pipeline import MASK_LABEL, masking_spans, rule_spans


class PIIDetected(ValueError):
    """Use a fixed exception message so the offending text cannot enter a trace."""


PHONE = re.compile(r"(?<![\w+])(?:\+?7|8)[ .()-]*\d{3}[ .()-]*\d{3}[ .()-]*\d{2}[ .()-]*\d{2}(?!\d)")
INTERNATIONAL_PHONE = re.compile(r"(?<![\w+])\+\d(?:[ .()-]*\d){8,14}(?!\d)")
FULL_NAME = re.compile(r"\b[А-ЯЁ][а-яё-]+ [А-ЯЁ][а-яё-]+ [А-ЯЁ][а-яё-]+(?:ич|на)\b")
ABSTRACT_NOUN = re.compile(r"(?:ходьба|[а-яё]+(?:ание|ение|ость))", re.I)
PERSONAL_FIELDS = {"full_name", "patient_name", "doctor_name", "patient_address", "фио"}
_PII_CHECK = ContextVar("harness_pii_check", default=True)


@contextmanager
def privacy_check(enabled):
    token = _PII_CHECK.set(enabled)
    try:
        yield
    finally:
        _PII_CHECK.reset(token)


def post_read(value):
    """Check all text fields, including nested MCP results; return the input unchanged."""
    if not _PII_CHECK.get():
        return value
    if isinstance(value, dict):
        for key, child in value.items():
            if (isinstance(key, str) and key.casefold() in PERSONAL_FIELDS and
                    isinstance(child, str) and MASK_LABEL.sub("", child).strip()):
                raise PIIDetected("pii_detected")
            post_read(key)
            post_read(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            post_read(child)
    elif isinstance(value, str):
        text = MASK_LABEL.sub(" ", value)
        if (PHONE.search(text) or INTERNATIONAL_PHONE.search(text) or FULL_NAME.search(text)
                or any(rule_spans(text))):
            raise PIIDetected("pii_detected")
        if len(text.strip()) > 1:
            for start, end, kind in masking_spans(text, use_rules=False):
                # Natasha sometimes labels standalone ICF nouns such as «Одевание» as people.
                if kind != "ИМЯ" or not ABSTRACT_NOUN.fullmatch(text[start:end]):
                    raise PIIDetected("pii_detected")
    return value
