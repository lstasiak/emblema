"""Arrays made without a random draw and their digest: what a function returns, held to the bit."""

import hashlib
from typing import Any

import numpy as np
from numpy.typing import NDArray


def patterned(hours: int, channels: int) -> NDArray[np.float64]:
    """``[hours, channels]``: every column its own values, an hour in thirteen of each missing."""
    hour = np.arange(hours)[:, None]
    channel = np.arange(channels)[None, :]
    values = ((hour * 31 + channel * 17) % 101) / 4.0 + channel
    out: NDArray[np.float64] = np.where((hour + 3 * channel) % 13 == 0, np.nan, values)
    return out


def digest_of(*parts: NDArray[Any] | str) -> str:
    """One digest over the parts in order: each array's shape and values, each name's text.

    A float is written as a double and anything else as an integer; a missing value as one bit
    pattern, since the pattern arithmetic leaves differs between processors. A name is written
    with its length, so two names side by side are not one.
    """
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, str):
            digest.update(f"{len(part)}:{part}".encode())
            continue
        if part.dtype.kind == "f":
            part = np.where(np.isnan(part), np.nan, part).astype("<f8")
        else:
            part = part.astype("<i8")
        digest.update(f"{part.dtype.str}{part.shape}".encode())
        digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()
