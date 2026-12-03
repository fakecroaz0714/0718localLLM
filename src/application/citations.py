"""Conservative normalization of source identifiers, without adding source support."""

from __future__ import annotations

import re

_GROUP = re.compile(r"\[(S\d+(?:(?:\s*,\s*S\d+)|(?:\s*[-–]\s*S?\d+))*)\]", re.IGNORECASE)


def normalize_citations(answer: str, valid_ids: set[str]) -> tuple[str, list[str]]:
    """Expand only valid, bounded citation groups; retain and flag invalid references.

    Converting [S1-S3] to [S1] [S2] [S3] is formatting, not a finding that
    those passages entail the answer. Unknown and descending ranges are never repaired.
    """
    valid = {value.upper() for value in valid_ids}
    warnings = []

    def expand(match):
        ids = []
        for token in match.group(1).split(","):
            token = token.strip().upper()
            pair = re.fullmatch(r"S(\d+)\s*[-–]\s*S?(\d+)", token)
            if pair:
                low, high = map(int, pair.groups())
                if high < low or high - low + 1 > len(valid):
                    warnings.append("Invalid or out-of-range citation: " + match.group(0))
                    return match.group(0)
                ids.extend("S" + str(i) for i in range(low, high + 1))
            else:
                ids.append(token)
        if any(identifier not in valid for identifier in ids):
            warnings.append("Unknown source citation: " + match.group(0))
            return match.group(0)
        return " ".join("[" + identifier + "]" for identifier in dict.fromkeys(ids))

    return _GROUP.sub(expand, answer), list(dict.fromkeys(warnings))
