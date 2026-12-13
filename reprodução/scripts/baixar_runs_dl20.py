"""Download the mirrored DL20 passage submissions and audit NIST checksums."""

import argparse
import gzip
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MIRROR = "https://api.github.com/repos/Parry-Parry/sigir25-annotation"


def read(url):
    with urlopen(Request(url, headers={"User-Agent": "DL20-reproduction"}), timeout=60) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ano", type=int, choices=[19, 20], default=20)
    year = parser.parse_args().ano
    out = ROOT / f"data/external/dl{year}-passages-runs-oficiais"
    nist_url = f"https://raw.githubusercontent.com/usnistgov/trec-browser/main/browser/src/docs/trec{year+9}/deep/runs.md"
    nist = {}
    for section in re.split(r"(?m)^#### ", read(nist_url).decode()):
        if "**Task:** passages" in section:
            name = re.search(r"/input\.([^/\s]+)\.gz", section)[1]
            nist[name] = re.search(r"\*\*MD5:\*\* `([a-f0-9]{32})`", section)[1]
    commit = json.loads(read(f"{MIRROR}/commits/main"))["sha"]
    tree = json.loads(read(f"{MIRROR}/git/trees/{commit}?recursive=1"))
    prefix = f"runs/trec-dl-20{year}/dl-{year}-official-input."
    paths = {entry["path"][len(prefix):-3]: entry["path"] for entry in tree["tree"]
             if entry["path"].startswith(prefix) and entry["path"].endswith(".gz")}
    if tree["truncated"] or len(nist) != {19: 37, 20: 59}[year] or paths.keys() != nist.keys():
        raise RuntimeError("The mirror does not match the NIST list of submissions.")
    out.mkdir(parents=True, exist_ok=True)

    def audit(run):
        url = f"https://raw.githubusercontent.com/Parry-Parry/sigir25-annotation/{commit}/{paths[run]}"
        dest = out / f"input.{run}.gz"
        compressed = read(url)
        raw = gzip.decompress(compressed)
        md5_gzip = hashlib.md5(compressed).hexdigest()
        md5_raw = hashlib.md5(raw).hexdigest()
        rows = [line.split() for line in raw.splitlines() if line.strip()]
        if not rows or any(len(row) != 6 for row in rows):
            raise RuntimeError(f"Invalid TREC format: {run}")
        run_tags = sorted({row[5].decode() for row in rows})
        if run_tags != [run]:
            raise RuntimeError(f"Unexpected run tags for {run}: {run_tags}")
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(compressed)
        tmp.replace(dest)
        return {"run": run, "url": url, "nist_md5": nist[run], "md5_gzip": md5_gzip,
                "md5_raw": md5_raw, "sha256_gzip": hashlib.sha256(compressed).hexdigest(),
                "matches_nist_md5": nist[run] in (md5_gzip, md5_raw),
                "rows": len(rows), "run_tags": run_tags}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(audit, sorted(nist)))
    (out / "manifest.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"{len(results)} submissions, {sum(r['matches_nist_md5'] for r in results)} NIST MD5 matches")


if __name__ == "__main__":
    main()
