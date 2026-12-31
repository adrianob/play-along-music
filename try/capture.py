"""Keeps what the readers' networks see on pages whose notes are known, to try changes to everything after them. Temporary.
    python try/capture.py <part> <of>   -> out/<piece>/<page>.{homr.pkl.xz,homr.xml,dets.json.gz,cop.xml}"""
import gzip, json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
import read
OUT = HERE / "out"
def one(p):
    name, n = p; t = time.monotonic(); to = OUT / name; to.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(2) as two:
            d = Path(d); pic = d / "page.png"
            with read.DRAWING: read.draw(name, n, pic)
            def homr():
                c = d / "homr.png"; c.write_bytes(pic.read_bytes())
                go = lambda: read.run([HERE / "homr-env/bin/python", HERE / "try/capture_homr.py", c, to / f"{n}.homr.pkl.xz"], HERE / "homr", d / "homr.log")
                code = go()
                if code == 2 and read.toned(pic, c): code = go(); (to / f"{n}.toned").touch()
                if code not in (0, 2): return (d / "homr.log").read_text()[-600:]
                if code == 0: (to / f"{n}.homr.xml.gz").write_bytes(gzip.compress(c.with_suffix(".musicxml").read_bytes()))
            def cop():
                xml = read.copisteria(pic, d)
                if xml: (to / f"{n}.cop.xml.gz").write_bytes(gzip.compress(xml.encode()))
                for x in d.glob("page.dets_*.json"): (to / f"{n}.{x.name[5:]}.gz").write_bytes(gzip.compress(x.read_bytes()))
            a, b = two.submit(homr), two.submit(cop); w = a.result(); b.result()
            print(name, n, f"{time.monotonic() - t:.0f} s", w or "", flush=True)
    except Exception as e: print(name, n, repr(e)[:500], flush=True)
pages = json.loads((HERE / "try/pages.json").read_text()); part, of = int(sys.argv[1]), int(sys.argv[2]); k = -(-len(pages) // of)
with ThreadPoolExecutor(2) as pool: list(pool.map(one, [tuple(p) for p in pages[part * k:(part + 1) * k]]))
