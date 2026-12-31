"""Cache public UCI archives without redistributing them."""

from pathlib import Path
import hashlib, urllib.request, zipfile, concurrent.futures

sources = {
    52: "ionosphere",
    151: "connectionist+bench+sonar+mines+vs+rocks",
    50: "image+segmentation",
    15: "breast+cancer+wisconsin+original",
    42: "glass+identification",
    33: "dermatology",
    19: "car+evaluation",
    111: "zoo",
    5: "arrhythmia",
    14: "breast+cancer",
    12: "balance+scale",
    75: "musk+version+2",
    72: "multiple+features",
    59: "letter+recognition",
    46: "hepatitis",
    105: "congressional+voting+records",
    13: "balloons",
    143: "statlog+australian+credit+approval",
    8: "audiology+standardized",
    74: "musk+version+1",
}


def fetch(i):
    p = Path(f"data/{i}.zip")
    try:
        if not p.exists():
            url = f"https://archive.ics.uci.edu/static/public/{i}/{sources[i]}.zip"
            raw = urllib.request.urlopen(url, timeout=40).read()
            p.write_bytes(raw)
        print(i, zipfile.ZipFile(p).namelist()[:10], flush=True)
        hashes = {
            k: v
            for v, k in (
                line.split()
                for line in Path("experiments/archives.sha256").read_text().splitlines()
            )
        }
        if hashlib.sha256(p.read_bytes()).hexdigest() != hashes[str(p)]:
            raise ValueError(f"Archive changed: {p}")
    except Exception as exc:
        raise RuntimeError(f"Check UCI archive {i}") from exc


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, sources))
