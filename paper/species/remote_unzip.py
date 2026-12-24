"""Extract selected members of a remote ZIP via HTTP range requests (no full download)."""
import io
import sys
import zipfile

import requests


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, block=8 << 20):
        self.url, self.pos, self.block = url, 0, block
        r = requests.head(url, allow_redirects=True, timeout=60)
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self._cache_start, self._cache = -1, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _fetch(self, start, end):
        for _ in range(5):
            try:
                r = requests.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"},
                                 timeout=300)
                if r.status_code == 206:
                    return r.content
            except requests.RequestException:
                pass
        raise IOError(f"range fetch failed {start}-{end}")

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        cs, ce = self._cache_start, self._cache_start + len(self._cache)
        if not (cs <= self.pos and self.pos + n <= ce):
            start = self.pos
            end = min(self.size, start + max(n, self.block))
            self._cache, self._cache_start = self._fetch(start, end), start
        off = self.pos - self._cache_start
        out = self._cache[off:off + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


if __name__ == "__main__":
    url, outdir, *patterns = sys.argv[1:]
    zf = zipfile.ZipFile(HTTPRangeFile(url))
    names = zf.namelist()
    if not patterns:
        print("\n".join(f"{i.filename}\t{i.file_size}" for i in zf.infolist()))
        sys.exit(0)
    for name in names:
        if any(p in name for p in patterns):
            print("extract", name, flush=True)
            zf.extract(name, outdir)
    print("ALL DONE")
