# Play Along: music

Public domain piano scores for the Play Along app, and what two sheet-music readers saw on their pages.

- `pieces.json` lists the pieces: title, composer, opus or catalogue number, period (`category`), key, level and source.
  Levels go from 1 (first pieces) to 9 (concert pieces) and are our own estimate. The PDFs carry the same details.
- `scores/` holds one PDF for each piece, named as `file` in the list.
- `readings/` holds what was read from each page. `read.py` says how.
- `notes/` holds the exact notes of pieces that were typeset from a file, taken from that file: `.jsonl.gz` is what
  LilyPond hears in the Mutopia Project's sources, `.mxl` is the MusicXML of a score shared on MuseScore. The app corrects
  the readings with them.

The first 618 pieces, mostly studies, came from the app's own collection. They have a `book` where they belong to one, and
no key and level yet. The exact notes of those that were typeset are already in their readings.

## Adding music

Add the PDFs and their entries in `pieces.json`, and push. GitHub reads the pages that have no reading yet, on up to 20
machines at once, and saves the readings here. Pages that failed are in the summary of the run; start the *Read* workflow
again to retry them.

Only music in the public domain belongs here, and only editions that are too. `source` says why and where from.

## The readers

[homr](https://github.com/adrianob/homr) and [copisteria](https://github.com/adrianob/copisteria), forks of the original
projects. `setup.sh` installs the versions in use. `wordreader.py` reads the words, fingerings and pedal signs with the
models of [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), as packaged by RapidOCR.
