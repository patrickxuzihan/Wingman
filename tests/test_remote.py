"""Pure parts of the network adapters. Nothing here touches the network."""

import io
import zipfile

import numpy as np
import pytest

from wingman.remote import (
    RangeReader,
    basic_auth,
    parse_content_range_size,
    parse_propfind,
    parse_s3_listing,
    s3_object_url,
)

S3_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>bucket</Name><Prefix></Prefix><KeyCount>3</KeyCount>
  <IsTruncated>true</IsTruncated>
  <NextContinuationToken>abc123</NextContinuationToken>
  <Contents><Key>part1/readme.txt</Key><Size>42</Size></Contents>
  <CommonPrefixes><Prefix>part1/</Prefix></CommonPrefixes>
  <CommonPrefixes><Prefix>part2/</Prefix></CommonPrefixes>
</ListBucketResult>"""

PROPFIND_XML = b"""<?xml version="1.0"?>
<d:multistatus xmlns:d="DAV:">
  <d:response><d:href>/public.php/webdav/</d:href>
    <d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop></d:propstat>
  </d:response>
  <d:response><d:href>/public.php/webdav/Real%20Data/</d:href>
    <d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop></d:propstat>
  </d:response>
  <d:response><d:href>/public.php/webdav/synthetic.zip</d:href>
    <d:propstat><d:prop><d:resourcetype/><d:getcontentlength>1048576</d:getcontentlength>
    </d:prop></d:propstat>
  </d:response>
</d:multistatus>"""


def test_parse_s3_listing() -> None:
    page = parse_s3_listing(S3_XML)
    assert page["prefixes"] == ["part1/", "part2/"]
    assert page["objects"] == [("part1/readme.txt", 42)]
    assert page["truncated"] is True
    assert page["next_token"] == "abc123"


def test_s3_object_url_quotes_keys() -> None:
    assert s3_object_url("b", "a dir/x.png") == "https://b.s3.amazonaws.com/a%20dir/x.png"


def test_parse_propfind() -> None:
    entries = parse_propfind(PROPFIND_XML)
    assert entries == [
        {"path": "/public.php/webdav/", "is_dir": True, "size": None},
        {"path": "/public.php/webdav/Real Data/", "is_dir": True, "size": None},
        {"path": "/public.php/webdav/synthetic.zip", "is_dir": False, "size": 1048576},
    ]


def test_content_range_and_auth() -> None:
    assert parse_content_range_size("bytes 0-0/12345") == 12345
    assert parse_content_range_size("bytes */12345") is None
    assert parse_content_range_size(None) is None
    assert basic_auth("token") == {"Authorization": "Basic dG9rZW46"}


def _in_memory_fetch(blob: bytes):
    calls = []

    def fetch(start: int, end: int) -> bytes:
        calls.append((start, end))
        return blob[start : end + 1]

    return fetch, calls


def test_range_reader_reads_and_seeks() -> None:
    blob = bytes(range(256)) * 40
    fetch, _ = _in_memory_fetch(blob)
    reader = RangeReader(fetch, len(blob), block_size=100)
    assert reader.read(10) == blob[:10]
    reader.seek(-5, io.SEEK_END)
    assert reader.read() == blob[-5:]
    reader.seek(1000)
    assert reader.read(250) == blob[1000:1250]  # large read bypasses the cache
    assert reader.read(0) == b""


def test_zip_member_is_read_without_downloading_the_archive() -> None:
    buffer = io.BytesIO()
    big = np.random.default_rng(0).bytes(2_000_000)
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("images/big.bin", big)
        zf.writestr("labels/dataset_all.yaml", "images: {}\n")
    blob = buffer.getvalue()
    fetch, _ = _in_memory_fetch(blob)
    reader = RangeReader(fetch, len(blob), block_size=64 * 1024)
    with zipfile.ZipFile(reader) as zf:
        names = sorted(i.filename for i in zf.infolist())
        text = zf.read("labels/dataset_all.yaml").decode()
    assert names == ["images/big.bin", "labels/dataset_all.yaml"]
    assert text == "images: {}\n"
    assert reader.bytes_fetched < 300_000


def test_range_reader_rejects_short_reads() -> None:
    reader = RangeReader(lambda start, end: b"x", 100, block_size=10)
    with pytest.raises(OSError, match="returned 1 bytes"):
        reader.read(5)
