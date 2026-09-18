# Security Policy

## Scope

A research tool, not production software. Even so, `app.py` accepts file uploads and the
scripts make network requests, so the following apply.

## Reporting a vulnerability

Email **e23cseu1448@bennett.edu.in** with "SECURITY" in the subject. Please include a
description, reproduction steps, and the affected file and version. Please do not open a
public issue for an unfixed vulnerability.

Expect an acknowledgement within 7 days. As an academic project maintained alongside
coursework, remediation timelines are best-effort.

## Known security-relevant design decisions

- **Uploaded filenames are untrusted** and are sanitized by `file_utils.sanitize_filename`
  before any filesystem use, then staged in a private `tempfile` directory. This replaced
  a path-traversal issue found in the pre-publication audit, where an upload path was
  built as `Path("/tmp") / uploaded_file.name` (see
  [REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md) §5). Regression tests live in
  `tests/test_file_utils.py::TestPathTraversal`.
- **FAISS indexes are deserialized with `allow_dangerous_deserialization=True`**, which
  pickles. **Only load an index you built yourself.** A malicious index file can execute
  code on load. Do not load indexes from untrusted sources.
- **Credentials come from the environment**, never from source. `.env` is gitignored.
  `HF_TOKEN` is the only secret the project reads.
- **PDF parsing** uses `pypdf` on user-supplied files; malformed PDFs are a known class of
  parser risk. Ingest only documents you trust.

## Deployment warning

`app.py` is built for local, single-user research use. It has **no authentication, no
authorization, no rate limiting and no upload size enforcement beyond Streamlit's
defaults**. Do not expose it to an untrusted network without putting those in front of it.

## Out of scope

Model outputs are not a security boundary. Hallucinated, biased or unsafe medical content
is a known and documented limitation ([MODEL_CARD.md](docs/MODEL_CARD.md)), not a
vulnerability. **This software is not a medical device and must not be used for clinical
decision-making.**
