"""从 Windows 直连续传官方 B3 权重，并核验后传回 Ubuntu。"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request
from urllib.parse import urlsplit


ROOT = "/home/banus/colorlift-b3"
OUT = Path(__file__).resolve().parents[1] / "安装包" / "b3_model"


def wsl_python(code, **kwargs):
    return subprocess.run(
        ["wsl.exe", "-d", "Ubuntu-22.04", "--", "python3", "-c", code],
        check=True, stderr=subprocess.PIPE, **kwargs,
    )


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = wsl_python(
        f"from pathlib import Path; print((Path({ROOT!r})/'publication/release_manifest.json').read_text())",
        stdout=subprocess.PIPE,
    )
    manifest = json.loads(result.stdout.decode("utf-8"))
    item = next(m for m in manifest["models"] if m["path"] == manifest["main_policy"])
    url = manifest["base_url"] + item["asset"]
    assert url.startswith("https://github.com/lhy3951886137-star/colorlift-b3/releases/download/")
    proxy = {}
    cached_url = OUT / "asset_url_proxy.txt"
    if cached_url.exists():
        candidate = cached_url.read_text(encoding="utf-8").strip()
        if urlsplit(candidate).netloc == "release-assets.githubusercontent.com":
            url = candidate
            proxy = {"http": "http://127.0.0.1:7897", "https": "http://127.0.0.1:7897"}
    target = OUT / item["asset"]
    ready = target.exists() and target.stat().st_size == item["bytes"] and sha(target) == item["sha256"]
    if not ready:
        # 只停止指定仓库内、参数完全匹配的旧下载器，不影响其他 Python 任务。
        stop = f"""from pathlib import Path
import os,signal,time
for p in Path('/proc').iterdir():
    if not p.name.isdigit(): continue
    try:
        args=(p/'cmdline').read_bytes().split(bytes([0]))
        if len(args)>=5 and args[1:4]==[b'scripts/download_artifacts.py',b'--profile',b'main'] and (p/'cwd').resolve()==Path({ROOT!r}):
            os.kill(int(p.name),signal.SIGTERM)
            print('Stopped stalled downloader:',p.name,flush=True)
    except (OSError,ProcessLookupError): pass
time.sleep(1)
"""
        result = wsl_python(stop, stdout=subprocess.PIPE)
        print(result.stdout.decode("utf-8"), flush=True)
        prefix = OUT / "ubuntu_download_prefix.partial"
        source = ROOT + "/" + item["path"] + ".partial"
        if not prefix.exists():
            with prefix.open("wb") as stream:
                subprocess.run(
                    ["wsl.exe", "-d", "Ubuntu-22.04", "--", "cat", source],
                    stdout=stream, stderr=subprocess.PIPE, check=True,
                )
        offset = prefix.stat().st_size
        if not 0 <= offset <= item["bytes"]:
            raise RuntimeError("Unexpected partial-file size; original preserved")
        print(f"Reusing {offset / 1048576:.1f} MiB; total {item['bytes'] / 1048576:.1f} MiB", flush=True)
        parts = OUT / "parts"
        parts.mkdir(exist_ok=True)
        chunk = 2 * 1024 * 1024
        ranges = [(start, min(start + chunk, item["bytes"]) - 1) for start in range(offset, item["bytes"], chunk)]

        def fetch(bounds):
            start, end = bounds
            piece = parts / f"{start:010d}-{end:010d}.part"
            if piece.exists() and piece.stat().st_size == end - start + 1:
                return piece
            for attempt in range(4):
                try:
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxy))
                    request = urllib.request.Request(url, headers={
                        "User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}",
                    })
                    with opener.open(request, timeout=35) as response:
                        expected_range = f"bytes {start}-{end}/{item['bytes']}"
                        if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                            raise RuntimeError("Server returned an unexpected byte range")
                        with piece.open("wb") as stream:
                            shutil.copyfileobj(response, stream, 128 * 1024)
                    if piece.stat().st_size != end - start + 1:
                        raise RuntimeError("Incomplete byte range")
                    return piece
                except Exception as error:
                    print(f"Range {start}: retry {attempt + 1}/4: {error}", flush=True)
                    if attempt == 3:
                        raise
                    time.sleep(1 + attempt)

        received = offset
        with ThreadPoolExecutor(max_workers=4) as pool:
            for future in as_completed([pool.submit(fetch, bounds) for bounds in ranges]):
                received += future.result().stat().st_size
                print(f"Downloaded {received / 1048576:.1f} / {item['bytes'] / 1048576:.1f} MiB", flush=True)
        assembled = OUT / (item["asset"] + ".assembling")
        with assembled.open("wb") as stream:
            with prefix.open("rb") as before:
                shutil.copyfileobj(before, stream)
            for start, end in ranges:
                with (parts / f"{start:010d}-{end:010d}.part").open("rb") as piece:
                    shutil.copyfileobj(piece, stream)
        if assembled.stat().st_size != item["bytes"] or sha(assembled) != item["sha256"]:
            raise RuntimeError("SHA-256 mismatch; original partial file preserved; not installing")
        assembled.replace(target)
    print("SHA-256 VERIFIED:", item["sha256"], flush=True)
    install = f"""from pathlib import Path
import sys,hashlib
p=Path({(ROOT + '/' + item['path'])!r})
expected={item['sha256']!r}
if p.exists():
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    if h!=expected: raise RuntimeError('Existing final model differs; refusing overwrite')
    print('Existing Ubuntu model already verified')
else:
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.windows-transfer')
    if temp.exists(): raise RuntimeError('Transfer temporary file exists; inspect before retry')
    h=hashlib.sha256()
    with temp.open('xb') as stream:
        while True:
            b=sys.stdin.buffer.read(1024*1024)
            if not b: break
            stream.write(b);h.update(b)
    if temp.stat().st_size!={item['bytes']} or h.hexdigest()!=expected:
        raise RuntimeError('Ubuntu transfer checksum failed')
    temp.rename(p)
    print('UBUNTU MODEL VERIFIED:',p)
"""
    with target.open("rb") as stream:
        result = wsl_python(install, stdin=stream, stdout=subprocess.PIPE)
    print(result.stdout.decode("utf-8"), flush=True)
    (OUT / "verified_download.json").write_text(json.dumps({
        "source": url, "bytes": item["bytes"], "sha256": item["sha256"],
        "ubuntu_path": ROOT + "/" + item["path"],
    }, indent=2), encoding="utf-8")
    print("DOWNLOAD AND INSTALL COMPLETE", flush=True)


if __name__ == "__main__":
    main()
