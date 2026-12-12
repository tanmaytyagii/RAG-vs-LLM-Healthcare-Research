# Limitations

- The starter CSV is a ten-question smoke fixture. It does not establish clinical generalizability or power.
- Corpus coverage, language, passage truncation and relevance labels constrain retrieval. Automated checks can miss near duplicates, and model pretraining membership is unknown.
- Lexical proxies and judge scores can disagree with human judgments. Expert clinical validation and genuine annotated calibration data are unavailable.
- Run reports can be regenerated from hashed scored rows. Rights and retention rules can limit rescoring or sharing. Interrupted runs can be inspected. A retry gets a new run ID.
- Model service behavior, cache state, runtime load and revision availability can vary. Peak hardware memory and billed cost are unavailable in the supplied pipeline.
