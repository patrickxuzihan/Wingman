"""Thin network adapters for probing remote datasets (standard library only).

Meant for Colab. Every read has a byte cap, so a probe cannot pull a whole dataset by
accident. Parsing helpers (``parse_*``) are pure and unit-tested; the functions that
touch the network are not exercised by the test suite.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

USER_AGENT = "wingman-data-probe"
DEFAULT_TIMEOUT_S = 60
MIB = 1024 * 1024


class DownloadTooLargeError(RuntimeError):
    pass


def request(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    retries: int = 2,
) -> Any:
    """``urlopen`` with a user agent and retries on connection errors and HTTP 5xx."""
    all_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=all_headers, method=method)
    for attempt in range(retries + 1):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries:
                raise
        time.sleep(2.0 * (attempt + 1))
    raise AssertionError("unreachable")


def fetch_bytes(
    url: str,
    *,
    max_bytes: int,
    headers: Mapping[str, str] | None = None,
    method: str = "GET",
    data: bytes | None = None,
) -> bytes:
    with request(url, headers=headers, method=method, data=data) as resp:
        body = resp.read(max_bytes + 1)
    if len(body) > max_bytes:
        raise DownloadTooLargeError(f"{url} returned more than {max_bytes} bytes")
    return body


def fetch_json(url: str, *, max_bytes: int = 8 * MIB, **kwargs: Any) -> Any:
    return json.loads(fetch_bytes(url, max_bytes=max_bytes, **kwargs))


def download(
    url: str, dest: Path, *, max_bytes: int, headers: Mapping[str, str] | None = None
) -> int:
    """Stream ``url`` to ``dest``; refuse anything larger than ``max_bytes``."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    written = 0
    try:
        with request(url, headers=headers) as resp, tmp.open("wb") as out:
            length = resp.headers.get("Content-Length")
            if length is not None and int(length) > max_bytes:
                raise DownloadTooLargeError(f"{url} is {length} bytes (cap {max_bytes})")
            while chunk := resp.read(MIB):
                written += len(chunk)
                if written > max_bytes:
                    raise DownloadTooLargeError(f"{url} exceeded the {max_bytes}-byte cap")
                out.write(chunk)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return written


def url_info(
    url: str, *, headers: Mapping[str, str] | None = None, peek_bytes: int = 65536
) -> dict[str, Any]:
    """Status, final URL, content type and length, and the page title if it is HTML.

    Reads at most ``peek_bytes`` of the body. Never raises; errors are reported.
    """
    try:
        with request(url, headers=headers, retries=1) as resp:
            head = resp.read(peek_bytes)
            info = {
                "status": resp.status,
                "final_url": resp.geturl(),
                "content_type": resp.headers.get("Content-Type"),
                "content_length": resp.headers.get("Content-Length"),
                "accept_ranges": resp.headers.get("Accept-Ranges"),
                "content_disposition": resp.headers.get("Content-Disposition"),
            }
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "error": str(exc.reason)}
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        return {"status": None, "error": f"{type(exc).__name__}: {exc}"}
    is_html = "html" in (info["content_type"] or "").lower()
    info["is_html"] = is_html
    if is_html:
        match = re.search(rb"<title[^>]*>(.*?)</title>", head, re.IGNORECASE | re.DOTALL)
        info["title"] = match.group(1).decode("utf-8", "replace").strip()[:200] if match else None
    return info


# ---------------------------------------------------------------------------
# Random access over HTTP Range requests (used to read single members of remote zips)
# ---------------------------------------------------------------------------


class RangeReader(io.RawIOBase):
    """Seekable read-only file over a ``fetch(start, end_inclusive) -> bytes`` function."""

    def __init__(
        self, fetch: Callable[[int, int], bytes], size: int, block_size: int = MIB
    ) -> None:
        super().__init__()
        if size < 0 or block_size <= 0:
            raise ValueError("size must be >= 0 and block_size > 0")
        self._fetch = fetch
        self._size = size
        self._block = block_size
        self._pos = 0
        self._cache_start = -1
        self._cache = b""
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def _get(self, start: int, end: int) -> bytes:
        data = self._fetch(start, end)
        self.bytes_fetched += len(data)
        if len(data) != end - start + 1:
            raise OSError(f"range {start}-{end} returned {len(data)} bytes")
        return data

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        want = min(len(view), self._size - self._pos)
        if want <= 0:
            return 0
        if want >= self._block:  # large read: one request, no caching
            view[:want] = self._get(self._pos, self._pos + want - 1)
            self._pos += want
            return want
        done = 0
        while done < want:
            block_start = (self._pos // self._block) * self._block
            if block_start != self._cache_start:
                block_end = min(block_start + self._block, self._size) - 1
                self._cache = self._get(block_start, block_end)
                self._cache_start = block_start
            offset = self._pos - block_start
            chunk = self._cache[offset : offset + (want - done)]
            view[done : done + len(chunk)] = chunk
            done += len(chunk)
            self._pos += len(chunk)
        return done


def parse_content_range_size(value: str | None) -> int | None:
    """Total size from a ``Content-Range: bytes 0-0/12345`` header."""
    if not value:
        return None
    match = re.fullmatch(r"bytes\s+\d+-\d+/(\d+)", value.strip())
    return int(match.group(1)) if match else None


def http_range_reader(
    url: str, headers: Mapping[str, str] | None = None, block_size: int = MIB
) -> RangeReader:
    """A :class:`RangeReader` over ``url``; fails if the server ignores Range requests."""
    base = dict(headers or {})
    with request(url, headers={**base, "Range": "bytes=0-0"}) as resp:
        if resp.status != 206:
            raise OSError(f"{url} does not support HTTP Range requests (status {resp.status})")
        size = parse_content_range_size(resp.headers.get("Content-Range"))
    if size is None:
        raise OSError(f"{url} sent no usable Content-Range header")

    def fetch(start: int, end: int) -> bytes:
        with request(url, headers={**base, "Range": f"bytes={start}-{end}"}) as resp:
            if resp.status != 206:
                raise OSError(f"range request to {url} returned status {resp.status}")
            return resp.read()

    return RangeReader(fetch, size, block_size)


def fetch_prefix(url: str, n_bytes: int, headers: Mapping[str, str] | None = None) -> bytes:
    """The first ``n_bytes`` of a remote file (one Range request)."""
    with request(url, headers={**(headers or {}), "Range": f"bytes=0-{n_bytes - 1}"}) as resp:
        return resp.read(n_bytes)


# ---------------------------------------------------------------------------
# Anonymous S3 listing (public buckets)
# ---------------------------------------------------------------------------

_S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def s3_object_url(bucket: str, key: str) -> str:
    return f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key)}"


def parse_s3_listing(xml_bytes: bytes) -> dict[str, Any]:
    """Prefixes, objects (key, size) and continuation token of a ListObjectsV2 reply."""
    root = ET.fromstring(xml_bytes)
    prefixes = [p.findtext(f"{_S3_NS}Prefix") for p in root.iter(f"{_S3_NS}CommonPrefixes")]
    objects = [
        (c.findtext(f"{_S3_NS}Key"), int(c.findtext(f"{_S3_NS}Size") or 0))
        for c in root.iter(f"{_S3_NS}Contents")
    ]
    truncated = (root.findtext(f"{_S3_NS}IsTruncated") or "false").lower() == "true"
    return {
        "prefixes": [p for p in prefixes if p is not None],
        "objects": [(k, s) for k, s in objects if k is not None],
        "truncated": truncated,
        "next_token": root.findtext(f"{_S3_NS}NextContinuationToken"),
    }


def s3_list(bucket: str, prefix: str = "", *, delimiter: str = "/", max_pages: int = 1) -> dict:
    prefixes: list[str] = []
    objects: list[tuple[str, int]] = []
    token = None
    truncated = False
    for _ in range(max_pages):
        params = {"list-type": "2", "prefix": prefix, "delimiter": delimiter}
        if token:
            params["continuation-token"] = token
        url = f"https://{bucket}.s3.amazonaws.com/?{urllib.parse.urlencode(params)}"
        page = parse_s3_listing(fetch_bytes(url, max_bytes=8 * MIB))
        prefixes += page["prefixes"]
        objects += page["objects"]
        truncated = page["truncated"]
        token = page["next_token"]
        if not truncated:
            break
    return {"prefixes": prefixes, "objects": objects, "truncated": truncated}


# ---------------------------------------------------------------------------
# WebDAV (Nextcloud public shares)
# ---------------------------------------------------------------------------

_DAV = "{DAV:}"
PROPFIND_BODY = (
    b'<?xml version="1.0"?><d:propfind xmlns:d="DAV:"><d:prop>'
    b"<d:resourcetype/><d:getcontentlength/></d:prop></d:propfind>"
)


def basic_auth(user: str, password: str = "") -> dict[str, str]:
    token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def parse_propfind(xml_bytes: bytes) -> list[dict[str, Any]]:
    """Entries of a WebDAV multistatus reply: decoded href path, is_dir, size."""
    root = ET.fromstring(xml_bytes)
    entries = []
    for response in root.iter(f"{_DAV}response"):
        href = response.findtext(f"{_DAV}href") or ""
        is_dir = response.find(f".//{_DAV}resourcetype/{_DAV}collection") is not None
        size_text = response.findtext(f".//{_DAV}getcontentlength")
        entries.append(
            {
                "path": urllib.parse.unquote(urllib.parse.urlparse(href).path),
                "is_dir": is_dir,
                "size": int(size_text) if size_text and size_text.isdigit() else None,
            }
        )
    return entries


def webdav_list(url: str, headers: Mapping[str, str]) -> list[dict[str, Any]]:
    body = fetch_bytes(
        url,
        method="PROPFIND",
        data=PROPFIND_BODY,
        headers={**headers, "Depth": "1", "Content-Type": "application/xml"},
        max_bytes=16 * MIB,
    )
    return parse_propfind(body)


def nextcloud_share_endpoints(host: str, token: str) -> list[tuple[str, dict[str, str]]]:
    """WebDAV base URLs (and auth headers) for a public Nextcloud share, old and new style."""
    return [
        (f"https://{host}/public.php/webdav", basic_auth(token)),
        (f"https://{host}/public.php/dav/files/{token}", {}),
    ]


def webdav_walk(
    base_url: str, headers: Mapping[str, str], *, max_requests: int = 200, max_depth: int = 6
) -> dict[str, Any]:
    """Breadth-first listing of a WebDAV tree. Paths are relative to ``base_url``."""
    base_path = urllib.parse.urlparse(base_url).path.rstrip("/")
    files: list[tuple[str, int | None]] = []
    dirs: list[str] = []
    queue: list[tuple[str, int]] = [("", 0)]
    requests_made = 0
    complete = True
    while queue:
        rel, depth = queue.pop(0)
        if requests_made >= max_requests:
            complete = False
            break
        url = base_url.rstrip("/") + "/" + urllib.parse.quote(rel)
        requests_made += 1
        for entry in webdav_list(url, headers):
            path = entry["path"]
            rel_path = path[len(base_path) :] if path.startswith(base_path) else path
            rel_path = rel_path.strip("/")
            if rel_path == rel.strip("/"):
                continue  # the listed folder itself
            if entry["is_dir"]:
                dirs.append(rel_path)
                if depth + 1 < max_depth:
                    queue.append((rel_path + "/", depth + 1))
                else:
                    complete = False
            else:
                files.append((rel_path, entry["size"]))
    return {"files": files, "dirs": dirs, "requests": requests_made, "complete": complete}
