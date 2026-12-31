"""Compares what the readers wrote with known notes, symbol by symbol. Temporary, to find out what the readers get wrong.

    python check.py score <folder with <piece>/<page>.json(.gz)> <out.json.gz> [part of]
    python check.py table <out.json.gz ...>          and with --base <file> what changed

truth.json.gz has the bars of every piece whose notes are known.
"""
import gzip, json, sys, re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).parent
ST = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11); LET = "CDEFGAB"
LOG = {"breve": -1, "whole": 0, "half": 1, "quarter": 2, "eighth": 3, "16th": 4, "32nd": 5, "64th": 6, "128th": 7}
NOTE_MARKS = ("staccato", "staccatissimo", "accent", "strong-accent", "tenuto", "fermata", "arpeggiate", "trill-mark", "mordent", "inverted-mordent", "turn", "inverted-turn", "tremolo")
POS = re.compile(r"imgpos: (-?\d+), (-?\d+)")
# a note: at, length, midi, line, staff, small, log, dots, tuplet, ties, marks, slurs, x, y, sign


def hands(parts):
    """Staff of every part's staves on the piano: (part, staff) -> 1 or 2"""
    out = {}
    single = [all(e.findtext("staff", "1") == "1" for e in p.iter("note")) for p in parts]
    for k, p in enumerate(parts):
        for s in range(1, 9):
            out[k, s] = (1 if 2 * k < len(parts) else 2) if len(parts) > 1 and all(single) else min(s, 2)
        if len(parts) > 1 and single[k] and not all(single):
            heard = [int(x.text) for x in p.iter("octave")]
            out[k, 1] = 1 if not heard or sum(heard) / len(heard) >= 4 else 2
    return out


def parse(xml):
    if not xml:
        return []
    root = ET.fromstring(xml, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    parts = root.findall("part"); hand = hands(parts); cols = [p.findall("measure") for p in parts]
    div = [1] * len(parts); out = []
    for i in range(max(map(len, cols), default=0)):
        b = dict(len=F(0), notes=[], rests=[], marks=[], rep=[0, 0, 0], time=None, key=None, clefs=[]); out.append(b)
        for k, ms in enumerate(cols):
            now = last = F(0)
            for e in ms[i] if i < len(ms) else ():
                if e.tag == "attributes":
                    div[k] = int(e.findtext("divisions") or div[k])
                    if e.find("time/beats") is not None: b["time"] = e.findtext("time/beats") + "/" + e.findtext("time/beat-type")
                    if e.find("key/fifths") is not None: b["key"] = int(e.findtext("key/fifths"))
                    b["clefs"] += [(str(now), hand[k, int(c.get("number", "1"))], c.findtext("sign", ""), c.findtext("clef-octave-change", "0")) for c in e.findall("clef")]
                elif e.tag in ("backup", "forward"):
                    now += F(e.findtext("duration", "0")) / div[k] * (-1 if e.tag == "backup" else 1); b["len"] = max(b["len"], now)
                elif e.tag == "barline":
                    for r in e.findall("repeat"): b["rep"][0 if r.get("direction") == "forward" else 1] = 1
                    if any(x.get("type") == "start" for x in e.findall("ending")): b["rep"][2] = 1
                elif e.tag == "direction":
                    at = now + F(e.findtext("offset", "0")) / div[k]; s = hand[k, int(e.findtext("staff", "1"))]
                    for t in e.iterfind("direction-type/*"):
                        if t.tag == "dynamics": b["marks"] += [("dynamic", d.text if d.tag == "other-dynamics" else d.tag, at, s) for d in t]
                        elif t.tag in ("wedge", "pedal", "octave-shift"): b["marks"].append((t.tag, t.get("type"), at, s))
                        elif t.tag in ("segno", "coda"): b["marks"].append(("sign", t.tag, at, s))
                elif e.tag == "note":
                    small, chord = e.find("grace") is not None, e.find("chord") is not None
                    length = F(0) if small else F(e.findtext("duration", "0")) / div[k]
                    at = last if chord else now
                    if not chord: last, now = now, now + length; b["len"] = max(b["len"], now)
                    s = hand[k, int(e.findtext("staff", "1"))]; log = LOG.get(e.findtext("type"), 2); dots = len(e.findall("dot"))
                    tm = e.find("time-modification"); tup = F(int(tm.findtext("normal-notes")), int(tm.findtext("actual-notes"))) if tm is not None else F(1)
                    p = e.find("pitch")
                    if p is None:
                        if e.find("rest") is not None and e.get("print-object") != "no": b["rests"].append((at, length, s, log, dots))
                        continue
                    o, alt = int(p.findtext("octave")), int(float(p.findtext("alter") or 0)); no = e.find("notations"); mk, sl = [], []
                    for no in e.findall("notations"):
                        for g in no:
                            if g.tag in ("articulations", "ornaments"): mk += [m.tag for m in g]
                            elif g.tag in ("fermata", "arpeggiate"): mk.append(g.tag)
                            elif g.tag == "slur": sl.append(g.get("type"))
                    pos = next((POS.search(c.text or "") for c in e if c.tag is ET.Comment and POS.search(c.text or "")), None)
                    b["notes"].append((at, length, 12 * (o + 1) + ST[p.findtext("step")] + alt, 7 * o + LET.index(p.findtext("step")), s, small, log, dots, tup,
                                       tuple(sorted({t.get("type") for t in e.findall("tie")})), tuple(m for m in mk if m in NOTE_MARKS), tuple(sl), int(pos[1]) if pos else None, int(pos[2]) if pos else None, e.findtext("accidental") or ""))
    return out


def dump(o):
    if isinstance(o, F): return str(o) if o.denominator > 1 else o.numerator
    raise TypeError(o)


def load_truth(names=None):
    T = json.loads(gzip.decompress((HERE / "truth.json.gz").read_bytes()))
    for f, x in T.items():
        for b in x["bars"]:
            b["len"] = F(b["len"]); b["notes"] = [(F(n[0]), F(n[1]), *n[2:5], bool(n[5]), n[6], n[7], F(n[8]), tuple(n[9]), tuple(n[10]) if n[10] is not None else None, *n[11:]) for n in b["notes"]]
            b["rests"] = [(F(r[0]), F(r[1]), *r[2:]) for r in b["rests"]]; b["marks"] = None if b["marks"] is None else [(m[0], m[1], F(m[2]), m[3]) for m in b["marks"]]
    return T


def align(A, B):
    """Bars of A and B in order. Also two for one where a bar line was missed or made up"""
    a = [Counter(n[2] for n in x["notes"] if not n[5]) for x in A]; b = [Counter(n[2] for n in x["notes"] if not n[5]) for x in B]
    na, nb = len(a), len(b); w = max(12, abs(na - nb) + 10); la = [x.total() for x in a]; lb = [x.total() for x in b]
    def un(x, y, l): return 1 - 2 * (x & y).total() / l if l else 0
    D = [{} for _ in range(na + 1)]; D[0][0] = (0, 0, 0)
    for i in range(na + 1):
        c = i * nb // max(na, 1); row = D[i]; up, up2 = D[i - 1] if i else {}, D[i - 2] if i > 1 else {}
        for j in range(max(0, c - w), min(nb, c + w) + 1):
            best = row.get(j, (1e9,))
            if i and j and j - 1 in up:
                u = up[j - 1][0]
                if u < best[0]: best = min(best, (u + un(a[i - 1], b[j - 1], la[i - 1] + lb[j - 1]), 1, 1))
            if i > 1 and j and j - 1 in up2 and up2[j - 1][0] + .4 < best[0]: best = min(best, (up2[j - 1][0] + un(a[i - 2] + a[i - 1], b[j - 1], la[i - 1] + la[i - 2] + lb[j - 1]) + .4, 2, 1))
            if i and j > 1 and j - 2 in up and up[j - 2][0] + .4 < best[0]: best = min(best, (up[j - 2][0] + un(a[i - 1], b[j - 2] + b[j - 1], la[i - 1] + lb[j - 2] + lb[j - 1]) + .4, 1, 2))
            if i and j in up: best = min(best, (up[j][0] + .8, 1, 0))
            if j and j - 1 in row: best = min(best, (row[j - 1][0] + .8, 0, 1))
            if best[0] < 1e9: row[j] = best
    i, j, P = na, nb, []
    if nb not in D[na]: return []
    while i or j:
        _, di, dj = D[i][j]; P.append((list(range(i - di, i)), list(range(j - dj, j)))); i -= di; j -= dj
    return P[::-1]


def votes(P, A, B):
    v = defaultdict(Counter)
    for x, y in P:
        for j in y:
            for n in B[j]["notes"]:
                for i in x:
                    for q in A[i]["notes"]:
                        if q[2] == n[2]: v[B[j].get("src"), n[4]][q[4]] += 1
    return {k: c.most_common(1)[0][0] for k, c in v.items()}


def compare(r, t, hd):
    src = t.get("src"); h = lambda s: hd.get((src, s), min(s, 2) or 1)
    T = [(*n[:4], h(n[4]), *n[5:]) for n in t["notes"]]; R = list(r["notes"]); E = []; pairs = []
    def take(same, kind=None):
        for n in sorted(T, key=lambda n: n[0]):
            c = [q for q in R if same(n, q)]
            if c:
                q = min(c, key=lambda q: (abs(q[0] - n[0]), q[6:9] != n[6:9])); T.remove(n); R.remove(q); pairs.append((n, q))
                if kind: E.append((kind, n, q))
    take(lambda n, q: n[2:6] == q[2:6] and n[0] == q[0] and n[6:9] == q[6:9])
    take(lambda n, q: n[2:6] == q[2:6] and n[0] == q[0])
    take(lambda n, q: n[2:6] == q[2:6])
    take(lambda n, q: n[2] == q[2] and n[4] == q[4], "small or big")
    take(lambda n, q: n[2] == q[2], "hand")
    near = lambda n, q: abs(n[0] - q[0]) <= F(1, 2)
    take(lambda n, q: n[3] == q[3] and near(n, q), "sign")
    take(lambda n, q: (n[2] - q[2]) % 12 == 0 and near(n, q), "octave")
    take(lambda n, q: n[0] == q[0] and n[4] == q[4] and abs(n[3] - q[3]) <= 2, "one or two lines off")
    take(lambda n, q: n[0] == q[0] and n[4] == q[4], "another line")
    E += [("small note missed" if n[5] else "note missed", n, None) for n in T] + [("small note invented" if q[5] else "note invented", None, q) for q in R]
    for n, q in pairs:
        if n[5] or q[5]: continue
        if n[8] != q[8]: E.append(("tuplet missed" if q[8] == 1 else "tuplet invented" if n[8] == 1 else "other tuplet", n, q))
        if n[6] != q[6]: E.append(("value", n, q))
        elif n[7] != q[7]: E.append(("dot missed" if n[7] > q[7] else "dot invented", n, q))
        for k in ("start", "stop"):
            if (k in n[9]) != (k in q[9]): E.append((f"tie {k} " + ("missed" if k in n[9] else "invented"), n, q))
    shifted = [(n, q) for n, q in pairs if n[0] != q[0] and not n[5] and not q[5]]
    if shifted: E.append(("start", *min(shifted, key=lambda p: p[0][0])))
    if r["len"] != t["len"]: E.append(("bar length", t["len"], r["len"]))
    if shifted or r["len"] != t["len"]:
        a, b = Counter((h(x[2]), x[3]) for x in t["rests"]), Counter((x[2], x[3]) for x in r["rests"])
        if a - b: E.append(("rest missed", [*(a - b).elements()], None))
        if b - a: E.append(("rest invented", None, [*(b - a).elements()]))
    M = []; has = Counter()
    if t["marks"] is not None:
        chords = defaultdict(lambda: [Counter(), Counter(), None])
        for n, q in pairs:
            if n[5] or q[5]: continue
            c = chords[n[0], n[4]]; c[2] = c[2] or (n, q)
            for k in (0, 1):
                x = (n, q)[k]
                for m in set(x[10] or ()): c[k][m] = 1
                for s in x[11] or (): c[k]["slur " + s] = max(1, c[k]["slur " + s])
        for w, o, where in chords.values():
            has.update(w)
            M += [(m + " missed", *where) for m in w - o] + [(m + " invented", *where) for m in o - w]
        for kind, tol in (("dynamic", 1), ("wedge", 1), ("pedal", 1), ("octave-shift", 2)):
            W, O = [m for m in t["marks"] if m[0] == kind], [m for m in r["marks"] if m[0] == kind]
            if kind == "pedal":
                W, O = [sorted({(kind, "press" if m[1] in ("start", "change", "resume") else "lift", m[2], 0) for m in z}) for z in (W, O)]
            has[kind] += len(W)
            for w in list(W):
                c = [o for o in O if o[1] == w[1] and abs(o[2] - w[2]) <= tol]
                if c: o = min(c, key=lambda o: abs(o[2] - w[2])); W.remove(w); O.remove(o)
            for w in list(W):
                if kind != "pedal" and (c := [o for o in O if abs(o[2] - w[2]) <= tol]): O.remove(c[0]); W.remove(w); M.append((kind + " misread", w, c[0]))
            M += [(kind + " missed", w, None) for w in W] + [(kind + " invented", None, o) for o in O]
        for k, name in enumerate(("repeat begins", "repeat ends", "ending")):
            if not src:
                has[name] += t["rep"][k]
                if t["rep"][k] != r["rep"][k]: M.append((name + (" missed" if t["rep"][k] else " invented"), None, None))
    return E, M, has


def score(name, truth, pages):
    """pages: [(number, [homr, copisteria, ...])]"""
    B = truth["bars"]; got = {}; have = {p for p, _ in pages}
    if truth["scan"]: B = [b for b in B if b["at"][0] in have]
    for v, who in enumerate(("homr", "copisteria")):
        A = []
        for p, r in pages:
            try: A += [b | dict(at=(p, i)) for i, b in enumerate(parse(r[v]))]
            except ET.ParseError: pass
        P = align(A, B); hd = votes(P, A, B); L = []; has = Counter()
        for x, y in P:
            if len(x) == 1 and len(y) == 1:
                E, M, h = compare(A[x[0]], B[y[0]], hd); has += h; L.append((A[x[0]]["at"], y[0], len(B[y[0]]["notes"]), E, M))
            elif x and y: L.append((A[x[0]]["at"], y[0], 0, [("bar line missed" if len(y) == 2 else "bar line invented", None, None)], []))
            elif not truth["scan"]: L.append((A[x[0]]["at"] if x else None, y[0] if y else None, 0, [("bar missed" if y else "bar invented", None, None)], []))
        got[who] = dict(bars=L, has=has)
    return dict(scan=truth["scan"], good=truth.get("good", True), sims=[b.get("sim", 1) for b in B] if truth["scan"] else None, **got)


def read_pages(folder):
    out = []
    for p in folder.glob("*.json*"):
        d = p.read_bytes(); out.append((int(p.name.split(".")[0]), json.loads(gzip.decompress(d) if p.suffix == ".gz" else d)))
    return sorted(out)


def _one(a):
    name, folder = a; global _T
    pages = read_pages(folder)
    return name, score(name, _T[name], pages) if pages else None


def _init():
    global _T
    _T = load_truth()


def table(D, scan, min_sim=.5):
    X = {f: x for f, x in D.items() if x["scan"] == scan and x["good"]}; W = ("homr", "copisteria"); H = []
    print("\n==", "SCANS" if scan else "TYPESET", len(X), "pieces")
    for who in W:
        K, S, N, has, P, T = Counter(), Counter(), Counter(), Counter(), defaultdict(Counter), Counter()
        for f, x in X.items():
            has.update(x[who]["has"])
            for at, j, n, E, M in x[who]["bars"]:
                if scan and j is not None and x["sims"][j] < min_sim: continue
                T["bars"] += 1; T["notes"] += n; ks = {e[0] for e in E}; T["wrong"] += bool(ks)
                for k in ks | {m[0] for m in M}: K[k] += 1; P[k][f] += 1
                N.update(e[0] for e in [*E, *M]); c = ks - {"start", "bar length", "rest missed", "rest invented"}
                if len(c) == 1: S[next(iter(c))] += 1
                elif ks and not c: K["only times or rests"] += 1; P["only times or rests"][f] += 1
        H.append((K, S, N, has, P)); print(f"{who:11} bars {T['bars']}  wrong {T['wrong']} ({T['wrong'] / max(1, T['bars']):.1%})  notes {T['notes']}")
    print(f"{'':27}{'homr bars':>10}{'alone':>6}{'pieces':>7}{'count':>7}{'top 5':>6}{'of':>7} | {'cop. bars':>10}{'alone':>6}{'pieces':>7}{'count':>7}{'top 5':>6}")
    for k in sorted({k for h in H for k in h[0]}, key=lambda k: -max(h[0][k] for h in H)):
        if max(h[0][k] for h in H) < 3: continue
        of = H[0][3].get(k.rsplit(" ", 1)[0], "")
        g = lambda h: f"{h[0][k]:10}{h[1][k]:6}{len(h[4][k]):7}{h[2][k]:7}{sum(n for _, n in h[4][k].most_common(5)) / max(1, h[0][k]):6.0%}"
        print(f"{k:27}{g(H[0])}{of:>7} | {g(H[1])}")


def load(paths):
    D = {}
    for p in paths: D |= json.loads(gzip.decompress(Path(p).read_bytes()))
    return D


def main():
    if sys.argv[1] == "score":
        from multiprocessing import Pool
        folder = Path(sys.argv[2]); part, of = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
        T = json.loads(gzip.decompress((HERE / "truth.json.gz").read_bytes())); names = [n for n in sorted(T, key=lambda n: -len(T[n]["bars"])) if (folder / n).is_dir()][part::of]; del T
        with Pool(None, _init) as pool: D = {n: x for n, x in pool.imap_unordered(_one, [(n, folder / n) for n in names]) if x}
        Path(sys.argv[3]).write_bytes(gzip.compress(json.dumps(D, default=dump).encode()))
        print(len(D), "pieces"); return
    D = load(a for a in sys.argv[2:] if a.endswith(".gz")); table(D, False); table(D, True)


if __name__ == "__main__":
    main()
