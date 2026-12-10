# Corpus snapshot and attribution

The `.txt` files in this folder are a frozen snapshot of plain-text extracts from
Wikipedia, used for the offline demo, the gold evaluation set and the tests.
Each document's page URL, revision id, timestamp and license are in `manifest.json`.

All text is © Wikipedia contributors, licensed CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/). Changes: converted to plain text.

The snapshot is committed on purpose. Wikipedia changes daily, and tests and the gold
labels must not depend on live pages. To refresh it, run
`python scripts/fetch_corpus.py --force`, then `dalil validate`, then re-check the
gold labels and re-run the evaluation.
