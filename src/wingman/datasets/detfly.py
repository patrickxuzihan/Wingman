"""Det-Fly (Q2b). Download links as published in github.com/Jake-WU/Det-Fly.

The images and annotations sit in shared folders (OneDrive/SharePoint and Baidu
NetDisk). Shared folders usually need a browser, so the probe only checks whether the
links answer from Colab and with what kind of page.
"""

from __future__ import annotations

README_URL = "https://github.com/Jake-WU/Det-Fly"

LINKS = {
    "onedrive_annotations": (
        "https://westlakeu-my.sharepoint.com/:f:/g/personal/zhengye_westlake_edu_cn/"
        "Em9kWPCMYm1KpFHnhVOTn9UBQfQ25m0lH67xIcULuYXYHw?e=AWZfiw"
    ),
    "onedrive_images": (
        "https://westlakeu-my.sharepoint.com/:f:/g/personal/zhengye_westlake_edu_cn/"
        "EqFYguroD9lEnVDTRkyoOJQBrHvndTQGa5f8EQurGRFUqQ?e=DXPQxN"
    ),
    "baidu_annotations": "https://pan.baidu.com/s/1v30h53xu0PmgwnarAaFK7A",
    "baidu_images": "https://pan.baidu.com/s/1A6D9j_PzcWLeYe9GQttypQ",
}


def direct_download_variant(url: str) -> str | None:
    """SharePoint links accept ``download=1``; returns None for other hosts."""
    if "sharepoint.com" not in url:
        return None
    return url + ("&" if "?" in url else "?") + "download=1"
