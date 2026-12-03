# Word reconstruction v1

A separate, dependency-free first pass for generating word hypotheses from the
existing Allosaurus phone tuples. It does not modify `allosaurus_analysis.py`.

## Files
- `word_reconstruction.py` — standalone reconstruction module
- `tests/test_word_reconstruction.py` — isolated unit tests

## Interface

```python
from word_reconstruction import (
    WordPronunciation,
    reconstruct_word_candidates,
    phones_from_syllable_candidates,
)

phones = [(0.0, 0.04, "p"), (0.05, 0.04, "r"), (0.10, 0.08, "i")]
lexicon = [WordPronunciation("uk", "при", ("p", "r", "i"))]
result = reconstruct_word_candidates(phones, lexicon)

for candidate in result.candidates:
    print(candidate.language, candidate.word, candidate.score,
          candidate.start, candidate.end)
```

`score` is a phone-sequence similarity score, **not** a probability.
The caller supplies the pronunciation lexicon as `WordPronunciation` records
or loads TSV rows with `load_simple_lexicon()`.

TSV format: `language<TAB>word<TAB>phone phone phone`

This version matches individual words against contiguous phone spans. It does
not yet identify language automatically, infer sentence boundaries, or produce
multiword sentence hypotheses. It preserves phones not covered by any returned
candidate as `unassigned_phones`.
