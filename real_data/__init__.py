"""
real_data — the parts of FinSight that run on REAL financial data.

Everything under this package uses genuinely real inputs:

  - Market prices come from Yahoo Finance via the `yfinance` library
    (free, no API key). Cached locally under data/ (gitignored).
  - Sentiment evaluation uses the Financial PhraseBank, a public dataset
    of ~4,800 finance sentences hand-labelled by finance experts.

The only synthetic element anywhere in this package is the *timing* of the
streaming replay in replay.py — the prices it replays are real, but they are
fed through the pipeline on an artificial clock. That is labelled clearly
where it happens.
"""
