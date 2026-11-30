"""把 Zenodo 上 LUNA25 的分割壓縮檔（luna25_images.zip.001 ~ .044）當成一個雲端 ZIP 來讀

只會下載真正要讀的那一段（HTTP Range），不用先把 160 GB 的壓縮檔整包抓下來。
類別內容取自 archive/dataset_crawler.py，另外加上網路失敗自動重試。
"""
import io
import time
import zipfile

import requests

LUNA25_IMG_RECORD_ID = "14223624"


class RemoteSplitZipFile(io.RawIOBase):
    """將 Zenodo 上的多個分割壓縮檔虛擬串接成單一可隨機讀取的雲端檔案"""

    def __init__(self, splits_info, retries: int = 5, timeout: int = 60):
        self.splits = []
        offset = 0
        for item in splits_info:
            size = item["size"]
            self.splits.append({
                "url": item["links"]["self"],
                "start": offset,
                "end": offset + size,
            })
            offset += size
        self.total_size = offset
        self.pos = 0
        self.retries = retries
        self.timeout = timeout
        self.session = requests.Session()

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.total_size + offset
        return self.pos

    def tell(self):
        return self.pos

    def _get(self, url: str, start: int, end: int) -> bytes:
        """下載 url 的 [start, end] 位元組；網路斷掉就等一下再試"""
        for attempt in range(1, self.retries + 1):
            try:
                resp = self.session.get(url, headers={"Range": f"bytes={start}-{end}"},
                                        timeout=self.timeout)
                resp.raise_for_status()
                return resp.content
            except requests.RequestException:
                if attempt == self.retries:
                    raise
                time.sleep(5 * attempt)

    def read(self, size=-1):
        if self.pos >= self.total_size or size == 0:
            return b""
        if size < 0 or self.pos + size > self.total_size:
            size = self.total_size - self.pos

        chunks = []
        remaining = size
        while remaining > 0 and self.pos < self.total_size:
            part = next(s for s in self.splits if s["start"] <= self.pos < s["end"])
            local_start = self.pos - part["start"]
            read_len = min(remaining, part["end"] - self.pos)
            data = self._get(part["url"], local_start, local_start + read_len - 1)
            chunks.append(data)
            self.pos += len(data)
            remaining -= len(data)
        return b"".join(chunks)

    def readinto(self, b):
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def open_luna25_zip(record_id: str = LUNA25_IMG_RECORD_ID) -> zipfile.ZipFile:
    """連到 Zenodo，回傳可以直接 zf.open(...) 的雲端 ZipFile（只讀目錄表，幾秒鐘）"""
    resp = requests.get(f"https://zenodo.org/api/records/{record_id}", timeout=30)
    resp.raise_for_status()
    splits = sorted(
        [f for f in resp.json().get("files", []) if f["key"].startswith("luna25_images.zip.")],
        key=lambda x: x["key"],
    )
    stream = io.BufferedReader(RemoteSplitZipFile(splits), buffer_size=4 * 1024 * 1024)
    return zipfile.ZipFile(stream, "r")
