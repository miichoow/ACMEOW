"""Conversion of internationalized domain names to A-labels.

RFC 8555 section 7.1.4 sends a ``dns`` identifier as it would appear in a
certificate (RFC 5280 section 7). RFC 9549 updates that section to IDNA2008,
so U-labels are converted as RFC 5891 specifies. Python's built-in ``idna``
codec implements IDNA2003 instead, which maps ``faß.de`` to the different
domain ``fass.de`` and accepts code points IDNA2008 disallows.
"""

from __future__ import annotations

import idna

MAX_LABEL_LENGTH = 63  # RFC 1035 section 2.3.4


def to_a_labels(name: str) -> str:
    """Convert every non-ASCII label of ``name`` to its IDNA2008 A-label.

    User input first goes through UTS #46 non-transitional mapping, which
    lowercases it and folds alternative dots, then each U-label is checked
    and converted as RFC 5891 section 4 requires. ASCII labels, including a
    leading ``*`` wildcard label, are kept as they are.

    Args:
        name: Domain name, possibly with U-labels.

    Returns:
        The name with A-labels; unchanged if it is already ASCII.

    Raises:
        UnicodeError: If a label is not a valid IDNA2008 label.
    """
    if name.isascii():
        return name
    mapped = idna.uts46_remap(name, std3_rules=False, transitional=False)
    labels: list[str] = []
    for label in mapped.split("."):
        if not label.isascii():
            label = idna.alabel(label).decode("ascii")
        if len(label) > MAX_LABEL_LENGTH:
            raise UnicodeError(f"label longer than {MAX_LABEL_LENGTH} octets: {label!r}")
        labels.append(label)
    return ".".join(labels)
