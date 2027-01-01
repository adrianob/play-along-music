"""Runs homr on one page and keeps what its networks saw, so that everything after them can be tried again without them.

    cd homr; python capture_homr.py page.png out.pkl.xz        reads
    cd homr; python capture_homr.py page.png in.pkl.xz replay  the same from what was kept -> page.musicxml
"""
import lzma, pickle, sys, os
sys.path.insert(0, os.getcwd())
import cv2
import numpy as np
from homr import main as M, staff_parsing as SP
from homr.transformer import decoder_inference as DI, staff2score as S2
from homr.transformer.vocabulary import EncodedSymbol

page, store, replay = sys.argv[1], sys.argv[2], len(sys.argv) > 3
png = lambda a: cv2.imencode(".png", (a > 0).astype(np.uint8) * 255)[1].tobytes()
un = lambda b: (cv2.imdecode(np.frombuffer(b, np.uint8), 0) > 0).astype(np.uint8)
HEADS = ("rhythm", "pitch", "lift", "position", "articulation", "slur")
if replay:
    kept = pickle.loads(lzma.decompress(open(store, "rb").read()))
else:
    kept = {"staffs": []}
    top = []
    old = DI.ScoreDecoder.generate

    def generate(self, *a, **k):
        # what else each symbol could have been: the four best of every head, with their logits
        net, steps = self.io_binding.get_outputs, []
        vocab = (self.inv_rhythm_vocab, self.inv_pitch_vocab, self.inv_lift_vocab, self.inv_position_vocab, self.inv_articulation_vocab, self.inv_slur_vocab)

        class Seen:
            def __getattr__(_, n): return getattr(io, n)
            def get_outputs(_):
                o = net(); row = []
                for v, x in zip(vocab, o[:6]):
                    z = x.numpy()[0, -1]; z = z - np.logaddexp.reduce(z.astype(np.float64)); b = np.argsort(-z)[:4]; row.append([(v[int(i)], round(float(z[i]), 2)) for i in b if z[i] > -9])
                steps.append(row); return o
        io = self.io_binding; self.io_binding = Seen()
        try: out = old(self, *a, **k)
        finally: self.io_binding = io
        kept["staffs"].append((out, steps[:len(out)]))
        return out
    DI.ScoreDecoder.generate = generate
    looks = S2.Staff2Score.predict
    def small(im, by):
        h, w = im.shape[:2]; a, b = round(h * by), round(w * by); out = np.full_like(im, 255)
        y, x = (h - a) // 2, (w - b) // 2; out[y:y + a, x:x + b] = cv2.resize(im, (b, a), interpolation=cv2.INTER_AREA); return out
    VIEWS = {"small": lambda im: small(im, .93), "bold": lambda im: cv2.erode(im, np.ones((2, 2), np.uint8)), "up": lambda im: np.roll(small(im, .97), -5, axis=0)}
    def predict(self, image):
        first = looks(self, image); n = len(kept["staffs"]); more = {}
        for name, view in VIEWS.items():
            looks(self, view(image)); more[name] = kept["staffs"].pop()
        assert len(kept["staffs"]) == n; kept.setdefault("views", []).append(more); return first
    S2.Staff2Score.predict = predict

if replay:
    def detect(path, config):
        image, crop = M.autocrop_with_offset(cv2.imread(path)); image = M.whiten_paper(image); shape = image.shape; image = M.resize_image(image); pre = M.color_adjust.apply_clahe(image)
        h, w = kept["shape"]; pre, image = cv2.resize(pre, (w, h)), cv2.resize(image, (w, h)); m = {k: un(v) for k, v in kept["masks"].items()}
        P = M.InputPredictions(original=image, preprocessed=pre, notehead=m["notehead"], symbols=m["symbols"], staff=m["staff"], clefs_keys=m["clefs_keys"], stems_rest=m["stems_rest"])
        d = M.Debug(P.original, path, False); f = M.Future(); f.set_result(""); return kept["multi"], P, d, f, 0, M.chain(M.undo_resize(shape, pre.shape), M.undo_crop(*crop))
    M.detect_staffs_in_image = detect; M.repair_systems = lambda d, m: m
    it = iter(kept["staffs"])
    class Again:
        def __init__(self, c): pass
        def predict(self, image): return pickle.loads(pickle.dumps(next(it)[0]))
    from homr import staff_parsing_tromr as T; T.Staff2Score = Again
else:
    was = M.detect_staffs_in_image
    def detect(path, config):
        r = was(path, config); P = r[1]
        kept["shape"] = P.preprocessed.shape[:2]; kept["masks"] = {k: png(getattr(P, k)) for k in ("notehead", "symbols", "staff", "clefs_keys", "stems_rest")}
        return r
    M.detect_staffs_in_image = detect
    fix = M.repair_systems
    def repair(d, m): r = fix(d, m); kept["multi"] = pickle.loads(pickle.dumps(r)); return r
    M.repair_systems = repair
    M.download_weights(False, False, False)
cfg = M.ProcessingConfig(False, False, False, False, -1, False, False, False, False)
try:
    M.run_homr([page], cfg, M.XmlGeneratorArguments(False, None, None))
except M.NoStaffDetectedError:
    sys.exit(2)
if not replay: open(store, "wb").write(lzma.compress(pickle.dumps(kept.get("views")), preset=4))
