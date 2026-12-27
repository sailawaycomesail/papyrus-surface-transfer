# SPDX-License-Identifier: MIT
"""Bounded, unsigned reads of public Vesuvius Zarr objects. No files are written.

An ETag is an opaque version validator. Always check a full-object checksum too.
CRC64/NVME detects accidental corruption. It cannot authenticate a release.
"""

import base64
import binascii
import http.client
import re
import ssl

HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
LIMIT = 8 * 1024 * 1024
TIMEOUT = 30


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _entry(byte):
    # Reflected CRC-64/NVME polynomial. Both initial value and final xor are all ones.
    for _ in range(8):
        byte = (byte >> 1) ^ (0x9A6C9329AC4BC9B5 if byte & 1 else 0)
    return byte


_TABLE = tuple(_entry(i) for i in range(256))


def crc64(data):
    """Base64 encoding of the eight big-endian checksum bytes, as returned by S3."""
    mask = (1 << 64) - 1
    value = mask
    for byte in data:
        value = _TABLE[(value ^ byte) & 255] ^ (value >> 8)
    return base64.b64encode((value ^ mask).to_bytes(8, "big")).decode("ascii")


def _etag(value):
    _require(isinstance(value, str), "Missing ETag.")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    _require(
        re.fullmatch(r"[0-9a-fA-F]{32}(?:-[1-9][0-9]{0,4})?", value),
        "Unexpected ETag format.",
    )
    return value


def _metadata(info):
    _require(isinstance(info, dict), "Expected public object metadata.")
    size = info.get("size")
    _require(
        type(size) is int and 0 < size <= LIMIT,
        "Object size outside the allowed range.",
    )
    etag = _etag(info.get("etag"))
    crc = info.get("crc64")
    _require(isinstance(crc, str) and len(crc) == 12, "Expected a CRC64/NVME checksum.")
    try:
        raw = base64.b64decode(crc, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("Invalid CRC64/NVME checksum.") from None
    _require(
        len(raw) == 8 and base64.b64encode(raw).decode("ascii") == crc,
        "Invalid CRC64/NVME checksum.",
    )
    return {"size": size, "etag": etag, "crc64": crc}


def verify(data, meta):
    """Check an entire body against the expected size and full-object checksum."""
    spec = _metadata(meta)
    _require(
        isinstance(data, bytes) and len(data) == spec["size"], "Object size mismatch."
    )
    _require(crc64(data) == spec["crc64"], "CRC64/NVME checksum mismatch.")


def _one(response, name):
    values = response.headers.get_all(name, [])
    _require(len(values) == 1, "Missing or duplicate " + name + ".")
    return values[0]


def _headers(response):
    status = response.status
    if status == 404:
        raise ValueError("S3 HTTP 404. Object unavailable. Sparse fill is unconfirmed.")
    if status == 412:
        raise ValueError("S3 HTTP 412. Expected object version changed.")
    _require(status == 200, f"S3 HTTP {status}. No verified object.")
    for key in ("Content-Range", "Content-Encoding", "Transfer-Encoding"):
        _require(key not in response.headers, "Unexpected partial or encoded response.")
    length = _one(response, "Content-Length")
    _require(re.fullmatch(r"[1-9][0-9]{0,6}", length), "Invalid object length.")
    _require(
        _one(response, "x-amz-checksum-type") == "FULL_OBJECT",
        "Expected a full-object checksum.",
    )
    return _metadata(
        {
            "size": int(length),
            "etag": _one(response, "ETag"),
            "crc64": _one(response, "x-amz-checksum-crc64nvme"),
        }
    )


def _request(key, expected):
    _require(
        isinstance(key, str)
        and len(key) <= 1024
        and re.fullmatch(
            r"PHerc[A-Za-z0-9]+/segments/[A-Za-z0-9_.-]+/(?:ink-labels|surface-volumes)/[A-Za-z0-9_./-]+\.zarr/[A-Za-z0-9_./-]+",
            key,
        )
        and not any(part in ("", ".", "..") for part in key.split("/")),
        "Unexpected public object key.",
    )
    headers = {"Accept-Encoding": "identity", "x-amz-checksum-mode": "ENABLED"}
    if expected is not None:
        headers["If-Match"] = '"' + expected["etag"] + '"'
    # A new direct HTTPS connection avoids redirects, credentials, cookies and proxy settings.
    connection = http.client.HTTPSConnection(
        HOST, timeout=TIMEOUT, context=ssl.create_default_context()
    )
    try:
        connection.request(
            "HEAD" if expected is None else "GET", "/" + key, headers=headers
        )
        with connection.getresponse() as response:
            current = _headers(response)
            if expected is None:
                return current
            _require(current == expected, "Public object changed between HEAD and GET.")
            data = response.read(current["size"] + 1)
    except (OSError, http.client.HTTPException):
        raise ValueError(
            "Could not read the public object. Completeness is unknown."
        ) from None
    finally:
        connection.close()
    verify(data, expected)
    return data


def head(key):
    """Return size, unquoted ETag and full CRC64/NVME, or fail closed."""
    return _request(key, None)


def fetch(key, meta):
    """Read only the expected S3 version and return verified bytes."""
    return _request(key, _metadata(meta))
