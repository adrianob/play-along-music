"""Reads the pages that have no reading yet: the notes with homr and copisteria, and what is printed around them.

    python read.py list              says how many pages are left, and into how many parts to split them
    python read.py read <part> <of>  reads one part of them into out/
    python read.py done <folder>     takes the pages which were read into that folder off the list in again.txt

A reading is readings/<piece>/<page>.json.gz: what homr saw and what copisteria saw, both as MusicXML, and the words,
fingerings and pedal signs that wordreader.py found. null instead of MusicXML means that no music was found.
A page on which a reader stopped gets no reading, so the next run tries it again. To read only the words again, put null
in their place. When homr or copisteria has become better, write the pages they should read again into again.txt, as
<piece>/<page>, or "homr: <piece>/<page>" if only homr is better: what is there stays in use until then. Where homr's
earlier reading was better (keep.txt), only copisteria reads again. Exact notes belong in notes/, never into a reading,
where the next one would replace them.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
AGAIN = HERE / "again.txt"
#: Pages where an earlier reading of homr's is better than what it finds now: whitening the paper costs them notes
KEEP = HERE / "keep.txt"
#: In a reading into which exact notes were put, as was done once. They may only be read over if notes/ has them too.
EXACT = '<miscellaneous-field name="notes">exact</miscellaneous-field>'
#: Machines that GitHub gives one account at the same time
MACHINES = 20
#: Setting up a machine takes about as long as reading a few pages
PAGES_WORTH_A_MACHINE = 3
#: Some of GitHub's machines are three times as fast as others. With small parts, the fast ones take more of them. A part
#: this size takes 15 to 40 minutes, of which one is for setting up.
PAGES_IN_A_PART = 100
#: So many parts GitHub allows in one run
MOST_PARTS = 256
#: Two pages at once, each with half of the four processors
AT_ONCE = 2
THREADS = {name: "2" for name in ("HOMR_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
PAGE_TIMEOUT = 1200
#: GitHub stops a job after 6 hours. What is not begun by then waits for the next run.
BEGIN_WITHIN = 5 * 3600
HOMR_FOUND_NOTHING = 2
#: Brightness from which a row of the picture counts as empty
WHITE = 250
# The same as in the app, because the places in a reading are those of this picture
DPI, MAX_WIDTH, MAX_HEIGHT = 300, 3500, 7000


def known(name: str, number: int) -> list | None:
    path = HERE / "readings" / name / f"{number}.json.gz"
    return json.loads(gzip.decompress(path.read_bytes())) if path.exists() else None


def again() -> list[str]:
    return AGAIN.read_text().splitlines() if AGAIN.exists() else []


#: Before a page in again.txt which only homr should read again
ONLY_HOMR = "homr: "


def keeps(name: str, number: int, before: list) -> bool:
    """Whether what homr saw there stays"""
    known = any((HERE / "notes" / f"{name}.{kind}").exists() for kind in ("jsonl.gz", "mxl"))
    return EXACT in (before[0] or "") and not known or KEEP.exists() and f"{name}/{number}" in KEEP.read_text().splitlines()


def missing() -> list[tuple[str, int]]:
    """Piece and page, from 1. Those of which only the words are missing come last, and then those to read again."""
    import pypdfium2

    found, better = [], {line.removeprefix(ONLY_HOMR) for line in again()}
    for piece in json.loads((HERE / "pieces.json").read_text()):
        name = piece["file"]
        pages = len(pypdfium2.PdfDocument(HERE / "scores" / f"{name}.pdf"))
        for n in range(1, pages + 1):
            if (r := known(name, n)) is None or r[2] is None:
                found.append((r is not None, name, n))
            elif f"{name}/{n}" in better:
                found.append((2, name, n))
    return [(name, n) for _, name, n in sorted(found, key=lambda f: f[0])]


#: The PDF library crashes when two threads use it at once
DRAWING = threading.Lock()


def draw(name: str, number: int, picture: Path) -> None:
    import pypdfium2

    page = pypdfium2.PdfDocument(HERE / "scores" / f"{name}.pdf")[number - 1]
    scale = min(DPI / 72, MAX_WIDTH / page.get_width(), MAX_HEIGHT / page.get_height())
    page.render(scale=scale).to_pil().convert("RGB").save(picture)


def run(command: list, cwd: Path, log: Path, **env: str) -> int:
    with log.open("w") as out:
        return subprocess.run([str(c) for c in command], cwd=cwd, env={**os.environ, **THREADS, **env}, stdout=out,
                              stderr=subprocess.STDOUT, timeout=PAGE_TIMEOUT).returncode


def toned(picture: Path, copy: Path) -> bool:
    """Gives the white parts of a scan, where another piece was taken away, the colour of its paper. False if it has none."""
    from PIL import Image, ImageStat

    page = Image.open(picture).convert("RGB")
    darkest, wide = page.convert("L").tobytes(), page.width
    white = [min(darkest[y * wide:(y + 1) * wide]) >= WHITE for y in range(page.height)]
    if all(white) or not any(white):
        return False
    rest = Image.new("L", page.size, 255)
    for y, empty in enumerate(white):
        if empty:
            rest.paste(0, (0, y, wide, y + 1))
    paper = tuple(ImageStat.Stat(page, rest).median)
    if min(paper) >= WHITE:
        return False
    page.paste(paper, mask=rest.point(lambda v: 255 - v))
    page.save(copy)
    return True


def homr(picture: Path, work: Path) -> str | None:
    copy = work / "homr.png"
    shutil.copy(picture, copy)
    command = [HERE / "homr-env/bin/python", "-m", "homr.main", "--no-title", copy], HERE / "homr", work / "homr.log"
    code = run(*command)
    if code == HOMR_FOUND_NOTHING and toned(picture, copy):  # white next to darker paper hides the staves from it
        code = run(*command)
    if code == HOMR_FOUND_NOTHING:
        return None
    if code:
        raise RuntimeError(f"homr stopped: {(work / 'homr.log').read_text()[-1500:]}")
    return copy.with_suffix(".musicxml").read_text()


def copisteria(picture: Path, work: Path) -> str | None:
    out = work / "copisteria"
    code = run([HERE / "copisteria-env/bin/python", "-m", "copisteria.pipeline", picture, "--out", out], HERE / "copisteria",
               work / "copisteria.log", PYTHONPATH="src")
    if code:
        raise RuntimeError(f"copisteria stopped: {(work / 'copisteria.log').read_text()[-1500:]}")
    found = next(out.glob("*.musicxml"), None)
    return found.read_text() if found else None


def words(picture: Path, work: Path) -> list[dict]:
    out = work / "words.json"
    if run([HERE / "homr-env/bin/python", HERE / "wordreader.py", picture, out], work, work / "words.log"):
        raise RuntimeError(f"wordreader stopped: {(work / 'words.log').read_text()[-1500:]}")
    return json.loads(out.read_text())


def read(page: tuple[str, int]) -> str | None:
    """Gives what went wrong, if anything"""
    name, number = page
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as here, ThreadPoolExecutor(3) as together:
            work = Path(here)
            picture = work / "page.png"
            with DRAWING:
                draw(name, number, picture)
            before = known(name, number)
            if not before:
                readers = (homr, copisteria, words)
            elif before[2] is None:
                readers = (words,)
            elif f"{ONLY_HOMR}{name}/{number}" in again():
                readers = () if keeps(name, number, before) else (homr,)
            else:
                readers = (copisteria,) if keeps(name, number, before) else (homr, copisteria)
            read_now = {r: found.result() for r, found in [(r, together.submit(r, picture, work)) for r in readers]}
            reading = [read_now.get(r) or (before[i] if before else None) for i, r in enumerate((homr, copisteria, words))]
            if words in read_now:
                reading[2] = read_now[words]  # a page may have none
        saved = OUT / name / f"{number}.json.gz"
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(gzip.compress(json.dumps(reading).encode(), mtime=0))
        print(f"{name}, page {number}: {time.monotonic() - started:.0f} s", flush=True)
        return None
    except Exception as e:  # one bad page must not stop the others
        print(f"{name}, page {number}: {e}", flush=True)
        return f"{name}, page {number}"


def done(folder: Path) -> None:
    read_now = {f"{p.parent.name}/{p.name.split('.')[0]}" for p in folder.glob("*/*.json.gz")}
    if left := [page for page in again() if page.removeprefix(ONLY_HOMR) not in read_now]:
        AGAIN.write_text("\n".join(left) + "\n")
    else:
        AGAIN.unlink(missing_ok=True)


def main() -> int:
    if sys.argv[1] == "done":
        done(Path(sys.argv[2]))
        return 0
    pages = missing()
    if sys.argv[1] == "list":
        parts = min(max(min(MACHINES, -(-len(pages) // PAGES_WORTH_A_MACHINE)), -(-len(pages) // PAGES_IN_A_PART)), MOST_PARTS)
        print(f"parts={json.dumps(list(range(parts)))}", f"of={parts}", sep="\n")
        print(f"{len(pages)} pages to read in {parts} parts", file=sys.stderr)
        return 0
    part, of = int(sys.argv[2]), int(sys.argv[3])
    until = time.monotonic() + BEGIN_WITHIN
    with ThreadPoolExecutor(AT_ONCE) as together:
        wrong = [w for w in together.map(lambda p: read(p) if time.monotonic() < until else None, pages[part::of]) if w]
    if wrong and "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            print("Not read:", *(f"- {w}" for w in wrong), sep="\n", file=summary)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
