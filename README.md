# Play Along: music

Free piano scores of public domain music for the Play Along app, and what two sheet-music readers saw on their pages.

- `pieces.json` lists the pieces: title, composer, opus or catalogue number, period (`category`), key, level and source.
  The level is from 1 (easy) to 9 (very difficult), and `levelFrom` says whose it is:
  - `Henle`: the [levels of difficulty](https://www.henle.de/Levels-of-Difficulty/) of G. Henle Verlag, as they are.
    The hardest movement of a sonata has the level of the whole.
  - `pianolibrary.org`: [Piano Library](https://www.pianolibrary.org/difficulty/), from 1 to 5 there. A set has the level
    of its hardest part.
  - `RCM Piano Syllabus 2022`: the syllabus of the Royal Conservatory of Music.
  - `IMSLP`: its [list of repertoire by level](https://imslp.org/wiki/Intermediate_Piano_Repertoire_by_Level).
  - `estimate`: found in none of them, a guess. Guesses for pieces that were found later were 0.8 too high on average.

  The last three scales are converted to Henle's by the pieces that both have. Most studies have no level.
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

Only music in the public domain belongs here. The edition has to be in the public domain too, or under a free licence that
allows sharing and changes, such as CC BY or CC BY-SA. `source` says why and where from, and names the typesetter and the
licence. What was read from a CC BY-SA score is under that licence as well. A free download is not enough: an arrangement of
a song that is still in copyright needs the permission of the song's owner.

Popular songs were published in the United States by 1930 and are in the public domain there. Other countries may differ.
Look at the copyright line on the page: later printings can hold a newer arrangement.

## Reading again

`again.txt` lists pages to read once more, after a reader has become better, with `homr: ` before those only homr reads.
A reading holds only what the readers saw.
Exact notes of typeset pieces are in `notes/`, and are put in whenever a piece is compiled, so a new reading can't lose them.
`keep.txt` names pages on which an earlier reading of homr's is better than what it finds now.

## The readers

[homr](https://github.com/adrianob/homr) and [copisteria](https://github.com/adrianob/copisteria), forks of the original
projects. homr reads piano scores with weights trained further on scans, under CC BY-SA 4.0 (release `scans-1` of the fork).
`setup.sh` installs the versions in use. `wordreader.py` reads the words, fingerings and pedal signs with the
models of [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), as packaged by RapidOCR.
