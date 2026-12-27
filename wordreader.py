"""Reads what is printed around the notes: words, fingerings, and the stars that release the pedal.

    homr-env/bin/python wordreader.py page.png out.json

It runs in homr's environment, which has the two PaddleOCR models it uses. Words are found on the whole page. Fingerings
are small shapes that stand alone, so each of those is read by itself. Where one touches a slur or a stem, it is found
because all fingerings of a page are printed alike. The same file is in the app's converter/playalong: change both.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

THREADS = 2
DARK = 140
#: Words are large enough to be found on a smaller picture, which takes half the time
ZOOM = 0.7
IS_TEXT, SURELY_TEXT, GROW = 0.3, 0.5, 1.6
LEAST_SURE = 0.3
#: Pixels
STRIP, OVERLAP = 500, 80
SURE = 0.9
#: Heights of a fingering in pixels, at 300 dots per inch
LOWEST, HIGHEST = 14, 56
#: How much higher or lower than the others a digit on the page can be
OTHER_HEIGHT = 1.5
#: Fewer digits than this on a page may as well be something else
EXAMPLES = 5
#: How alike two pictures must be, 1 being the same. Different digits of a page are less alike than this, except 1 and 4.
ALIKE, ALIKE_1, ALIKE_4_WITHOUT_1 = 0.7, 0.8, 0.85
#: Half the height and width of the picture of a digit, in digit heights: some white around it belongs to it
HALF_HEIGHT, HALF_WIDTH = 0.62, 0.42
PATTERNS = 2
#: A place must have at least this share of the pattern's contrast
CONTRAST = 0.4


class Text(NamedTuple):
    text: str
    sure: float
    left: float
    top: float
    right: float
    bottom: float

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def middle(self) -> tuple[float, float]:
        return (self.left + self.right) / 2, (self.top + self.bottom) / 2


class Models:
    def __init__(self) -> None:
        import importlib.util

        import onnxruntime

        folder = Path(importlib.util.find_spec("rapidocr").origin).parent / "models"
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = THREADS, 1
        options.enable_cpu_mem_arena = False
        self._find, self._read = (onnxruntime.InferenceSession(str(folder / f"PP-OCRv6_{kind}_small.onnx"), options, providers=["CPUExecutionProvider"])
                                  for kind in ("det", "rec"))
        self._letters = ["", *self._read.get_modelmeta().custom_metadata_map["character"].split("\n"), " "]
        # It also knows Chinese, which it sees in smudges
        self._latin = np.array([len(c) < 2 and (not c or 32 <= ord(c) < 127 or 0xA1 <= ord(c) < 0x180 or c in "–—‘’“”„…") for c in self._letters])

    def find(self, page: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Where on the page there are words: left, top, right, bottom. In strips, because a whole page takes 3 GB."""
        found = []
        for start in range(0, page.shape[0], STRIP):
            above, below = start - OVERLAP if start else 0, min(page.shape[0], start + STRIP + OVERLAP)
            found += [(left, top + above, right, bottom + above) for left, top, right, bottom in self._find_in(page[above:below])
                      if start <= (top + bottom) / 2 + above < start + STRIP]
        return found

    def _find_in(self, page: np.ndarray) -> list[tuple[float, float, float, float]]:
        height, width = page.shape
        h, w = (max(32, round(x * ZOOM / 32) * 32) for x in page.shape)
        x = cv2.cvtColor(cv2.resize(page, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR).astype(np.float32) / 255
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        likely = self._find.run(None, {self._find.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
        number, labels, about, _ = cv2.connectedComponentsWithStats(cv2.dilate((likely > IS_TEXT).astype(np.uint8), np.ones((2, 2), np.uint8)))
        found = []
        for i in range(1, number):
            left, top, wide, high, _ = about[i]
            here = slice(top, top + high), slice(left, left + wide)
            if min(wide, high) < 4 or likely[here][labels[here] == i].mean() < SURELY_TEXT:
                continue
            more = wide * high * GROW / (2 * (wide + high))
            found.append((max(0, (left - more) * width / w), max(0, (top - more) * height / h),
                          min(width, (left + wide + more) * width / w), min(height, (top + high + more) * height / h)))
        return found

    def read(self, pictures: list[np.ndarray], at_once: int = 32) -> list[tuple[str, float]]:
        """What is written on each picture, and how sure that is"""
        order = sorted(range(len(pictures)), key=lambda i: pictures[i].shape[1] / pictures[i].shape[0])
        out: list[tuple[str, float]] = [("", 0.0)] * len(pictures)
        for start in range(0, len(order), at_once):
            some = order[start:start + at_once]
            scaled = [cv2.resize(p, (max(8, math.ceil(48 * p.shape[1] / p.shape[0])), 48)) for p in (pictures[i] for i in some)]
            x = np.zeros((len(some), 3, 48, max(48, *(s.shape[1] for s in scaled))), np.float32)
            for k, s in enumerate(scaled):
                x[k, :, :, :s.shape[1]] = s.astype(np.float32) / 127.5 - 1
            y = np.where(self._latin, self._read.run(None, {self._read.get_inputs()[0].name: x})[0], 0)
            for i, letters, sure in zip(some, y.argmax(2), y.max(2)):
                new = (letters != 0) & np.concatenate([[True], letters[1:] != letters[:-1]])
                if new.any():
                    out[i] = "".join(self._letters[n] for n in letters[new]).strip(), float(sure[new].mean())
        return out


def read_page(page: np.ndarray, models: Models) -> list[Text]:
    """`page` is grey, as an array of rows"""
    places = [p for p in models.find(page) if 12 <= p[3] - p[1] < 1.6 * (p[2] - p[0])]
    read = models.read([page[int(t):math.ceil(b), int(l):math.ceil(r)] for l, t, r, b in places], 16)
    words = [Text(text, sure, *place) for (text, sure), place in zip(read, places)
             if text and sure >= LEAST_SURE and not re.fullmatch(r"[\s1-5*.,]*", text)]
    signs = _signs(page, models, words)
    return words + signs + _touching(page, models, words + signs)


def _signs(page: np.ndarray, models: Models, words: list[Text]) -> list[Text]:
    """Digits and stars that touch nothing"""
    boxes, pictures = [], []
    number, labels, about, _ = cv2.connectedComponentsWithStats((page < DARK).astype(np.uint8))
    for i in range(1, number):
        left, top, w, h, dark = (int(x) for x in about[i])
        if not (LOWEST <= h <= HIGHEST and 4 <= w <= 1.3 * h and dark >= 30):
            continue
        here = slice(top, top + h), slice(left, left + w)
        alone = np.where((labels[here] != i) & (labels[here] != 0), 255, page[here]).astype(np.uint8)
        edge = round(0.22 * h)
        side = edge + max(0, (round(0.6 * h) - w) // 2)
        boxes.append((left, top, left + w, top + h))
        pictures.append(cv2.copyMakeBorder(alone, edge, edge, side, side, cv2.BORDER_CONSTANT, value=255))
    found = []
    for (text, sure), box in zip(models.read(pictures, 64), boxes):
        if not re.fullmatch("[1-5]", text) or sure < 0.5:
            if not _is_star(page, box):
                continue
            text, sure = "*", 1.0
        sign = Text(text, sure, *box)
        if text == "1" and _tapers(page, box):
            continue
        if not any(_beside(sign, b) for b in boxes if b is not box) and not any(_holds(w, sign) for w in words):
            found.append(sign)
    digits = [s.height for s in found if s.text in "2345" and s.sure >= SURE]
    if len(digits) >= EXAMPLES:
        usual = float(np.median(digits))
        found = [s for s in found if s.text == "*" or usual / OTHER_HEIGHT < s.height < usual * OTHER_HEIGHT]
    return found


def _beside(sign: Text, other: tuple[int, int, int, int]) -> bool:
    """Whether they are parts of the same number or word"""
    left, top, right, bottom = other
    return abs(top + bottom - sign.top - sign.bottom) < 0.8 * sign.height and 0.5 * sign.height < bottom - top < 1.7 * sign.height \
        and -2 < max(left - sign.right, sign.left - right) < 0.35 * sign.height


def _holds(word: Text, sign: Text) -> bool:
    x, y = sign.middle
    return word.left <= x <= word.right and word.top <= y <= word.bottom and bool(re.search(r"[^\W\d_]{2}|=", word.text))


def _tapers(page: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """Like the wedge over a short note. A 1 is at the bottom as wide as in the middle, or stands on a foot."""
    left, top, right, bottom = box
    dark, high = page[top:bottom, left:right] < DARK, bottom - top
    middle, end = dark[round(0.4 * high):round(0.6 * high)], dark[round(0.8 * high):]
    return np.count_nonzero(end.any(0)) < 0.8 * np.count_nonzero(middle.any(0))


def _is_star(page: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """It is round, and has eight points"""
    left, top, right, bottom = box
    dark = page[top:bottom, left:right] < DARK
    h, w = dark.shape
    if h < 20 or not 0.85 < w / h < 1.18 or not 0.25 < dark.mean() < 0.7:
        return False
    around = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    points = []
    for out in (0.72, 0.8, 0.88):
        ring = dark[np.round((h - 1) / 2 * (1 + out * np.sin(around))).astype(int), np.round((w - 1) / 2 * (1 + out * np.cos(around))).astype(int)]
        points.append(np.count_nonzero(ring != np.roll(ring, 1)) // 2)
    return 7 <= max(points) <= 9


def _touching(page: np.ndarray, models: Models, texts: list[Text]) -> list[Text]:
    """Digits like those already found, where they touch something else"""
    read = [t for t in texts if t.sure >= SURE and re.fullmatch("[1-5]", t.text)]
    if len(read) < EXAMPLES:
        return []
    height = float(np.median([t.height for t in read]))
    read = [t for t in read if 0.7 * height < t.height < 1.4 * height]
    dark = 1 - page.astype(np.float32) / 255
    patterns = {d: _patterns([p for t in read if t.text == d and (p := _cut(dark, t, height)) is not None]) for d in "12345"}
    known = {d for d in patterns if patterns[d]}
    likely = sorted((place, digit) for digit in known for pattern in patterns[digit] for place in _places(dark, pattern, least_alike(digit, known)))
    new, taken = [], [t for t in texts if t.sure >= 0.5]
    w, h = 0.3 * height, 0.5 * height
    for (alike, x, y), digit in reversed(likely):
        if any(t.left - w < x < t.right + w and t.top - w < y < t.bottom + w for t in taken) or _is_line(page, x, y, height, digit):
            continue
        new.append(Text(digit, 1, x - w, y - h, x + w, y + h))
        taken.append(new[-1])
    # A stem is like a 1 too, and a crossing like a 4, so they have to be read as well
    up, side = HALF_HEIGHT * height, 0.45 * height
    pictures = [page[max(0, int(y - up)):int(y + up) + 1, max(0, int(x - side)):int(x + side) + 1] for x, y in (t.middle for t in new)]
    again = models.read([cv2.copyMakeBorder(p, 3, 3, 6, 6, cv2.BORDER_CONSTANT, value=255) for p in pictures], 64)
    return [t for t, (text, sure) in zip(new, again) if text.strip(" .,-_|") == t.text and sure >= 0.5]


def _is_line(page: np.ndarray, x: float, y: float, height: float, digit: str) -> bool:
    """Whether a stem or a line of the staff goes on beyond the place where a digit seems to be"""
    def part(up: float, down: float, left: float, right: float) -> np.ndarray:
        return page[max(0, round(y + up * height)):max(0, round(y + down * height)) + 1, max(0, round(x + left * height)):max(0, round(x + right * height)) + 1] < DARK

    column, rows = part(-0.9, 0.9, -0.4, 0.4), part(-0.5, 0.5, -1.1, 1.1)
    upright = column.size > 0 and column.mean(0).max() > 0.93
    across = rows.size > 0 and cv2.dilate(rows.astype(np.uint8), np.ones((3, 1), np.uint8)).mean(1).max() > 0.95
    if digit not in "14":
        return upright and across
    if upright or across or digit == "4":
        return upright or across
    ends = part(-0.95, -0.6, -0.3, 0.3), part(0.6, 0.95, -0.3, 0.3)
    corners = part(0.2, 0.8, 0.4, 1.1), part(0.2, 0.8, -1.1, -0.4)  # of the brackets that show the pedal
    return any(e.size > 0 and e.mean(0).max() > 0.9 for e in ends) or any(c.size > 0 and c.mean(1).max() > 0.95 for c in corners)


def least_alike(digit: str, known: set[str]) -> float:
    if digit == "1":
        return ALIKE_1
    return ALIKE_4_WITHOUT_1 if digit == "4" and "1" not in known else ALIKE


def _cut(dark: np.ndarray, t: Text, height: float) -> np.ndarray | None:
    x, y = (round(m) for m in t.middle)
    h, w = round(HALF_HEIGHT * height), round(HALF_WIDTH * height)
    if x < w or y < h or x + w >= dark.shape[1] or y + h >= dark.shape[0]:
        return None
    return dark[y - h:y + h + 1, x - w:x + w + 1]


def _patterns(examples: list[np.ndarray]) -> list[np.ndarray]:
    """The examples most like all the others: one that was misread, or has a line through it, is none"""
    examples = examples[:12]
    if len(examples) < 2:
        return examples
    likeness = [np.median([_likeness(e, o) for o in examples if o is not e]) for e in examples]
    best = sorted(range(len(examples)), key=lambda i: -likeness[i])
    return [examples[i] for i in best[:PATTERNS] if likeness[i] >= ALIKE]


def _likeness(a: np.ndarray, b: np.ndarray, off: int = 3) -> float:
    """Of two pictures of the same size, one of them moved by up to a few pixels"""
    return float(cv2.matchTemplate(cv2.copyMakeBorder(a, off, off, off, off, cv2.BORDER_CONSTANT, value=0), b, cv2.TM_CCOEFF_NORMED).max())


def _places(dark: np.ndarray, pattern: np.ndarray, least: float) -> list[tuple[float, float, float]]:
    """Likeness and middle of every place that looks like the pattern"""
    h, w = pattern.shape
    alike = cv2.matchTemplate(dark, pattern, cv2.TM_CCOEFF_NORMED)
    peaks = (alike >= least) & (alike >= cv2.dilate(alike, np.ones((5, 5), np.uint8)))
    contrast, found = float(pattern.std()), []
    for y, x in zip(*np.nonzero(peaks)):
        if dark[y:y + h, x:x + w].std() > CONTRAST * contrast:  # an empty place is like everything
            found.append((float(alike[y, x]), float(x + (w - 1) / 2), float(y + (h - 1) / 2)))
    return found


def main(picture: Path, out: Path) -> None:
    cv2.setNumThreads(THREADS)
    page = cv2.imread(str(picture), cv2.IMREAD_GRAYSCALE)
    found = [{"text": t.text, "sure": round(t.sure, 3), **{k: round(float(getattr(t, k))) for k in ("left", "top", "right", "bottom")}}
             for t in read_page(page, Models())]
    half = out.with_suffix(".part")
    half.write_text(json.dumps(found, ensure_ascii=False))
    half.rename(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
