#!/usr/bin/env python3
"""
scripts/fetch_corpus.py
=======================
Build a reproducible retrieval corpus from PubMed Central Open Access articles.

Usage:
    python scripts/fetch_corpus.py --sample           # small deterministic test corpus
    python scripts/fetch_corpus.py --query "sepsis management guideline" --limit 10
    python scripts/fetch_corpus.py --pmcid PMC13579408 --pmcid PMC13584476
    python scripts/fetch_corpus.py --verify           # re-check checksums of an existing corpus

Why this exists
---------------
Before the audit, ``data/sample_medical_papers/`` shipped no documents at all, so nobody
could reproduce a retrieval result end to end. This script rebuilds a corpus from a
citable, openly licensed source and records exactly what it fetched.

Licensing
---------
Only articles carrying a Creative Commons or public-domain licence are kept. Every other
article is **skipped and reported**, never silently included: PMC's "open access" filter
includes articles whose terms do not permit redistribution, and this repository does not
redistribute the article text either way — it records how to re-fetch it.

For every document the corpus manifest records the source URL, title, PMCID, licence,
retrieval timestamp, byte count and SHA-256, so a reviewer can confirm that the corpus a
run used is the corpus they are looking at.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from logging_utils import get_logger  # noqa: E402

logger = get_logger(__name__)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ALI_NS = "{http://www.niso.org/schemas/ali/1.0/}"
XLINK_NS = "{http://www.w3.org/1999/xlink}"

#: A small fixed PMCID set, so `--sample` produces the same corpus for everyone.
#: These are resolved and licence-checked at fetch time like any other article; the
#: pinned list only fixes *which* articles, not what they contain.
SAMPLE_PMCIDS = [
    "PMC13579408",
    "PMC13584476",
]

CORPUS_MANIFEST = "corpus_manifest.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def esearch(query: str, limit: int) -> list[str]:
    """Search PMC for open-access articles matching `query`. Returns internal PMC ids."""
    import requests

    response = requests.get(
        f"{EUTILS}/esearch.fcgi",
        params={
            "db": "pmc",
            "term": f"{query} AND open access[filter]",
            "retmax": str(limit),
            "retmode": "json",
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["esearchresult"]["idlist"]


def efetch(pmc_ids: list[str]) -> bytes:
    """Fetch JATS XML for a batch of PMC ids."""
    import requests

    response = requests.get(
        f"{EUTILS}/efetch.fcgi",
        params={"db": "pmc", "id": ",".join(pmc_ids), "retmode": "xml"},
        timeout=90,
    )
    response.raise_for_status()
    return response.content


def extract_licence(article: ET.Element) -> str | None:
    """Return the article's licence URL, or None when it cannot be determined."""
    permissions = article.find("./front/article-meta/permissions")
    if permissions is None:
        return None
    ref = permissions.find(f".//{ALI_NS}license_ref")
    if ref is not None and (ref.text or "").strip():
        return ref.text.strip()
    licence = permissions.find(".//license")
    if licence is not None:
        uri = licence.find(f".//uri[@{XLINK_NS}href]")
        if uri is not None:
            return uri.get(f"{XLINK_NS}href")
        text = " ".join(licence.itertext())
        match = re.search(r"https?://creativecommons\.org/\S+", text)
        if match:
            return match.group(0).rstrip(".)")
    return None


def licence_is_acceptable(licence_url: str | None) -> bool:
    if not licence_url:
        return False
    from urllib.parse import urlparse

    url = urlparse(licence_url.strip())
    return (
        url.scheme in {"https", "http"}
        and url.netloc.lower() in {"creativecommons.org", "www.creativecommons.org"}
        and not url.query
        and not url.fragment
        and re.fullmatch(
            r"/(?:licenses/by/(?:1\.0|2\.0|2\.5|3\.0|4\.0)|publicdomain/(?:zero|mark)/1\.0)/?",
            url.path,
        )
        is not None
    )


def extract_text(article: ET.Element) -> str:
    """Flatten an article's abstract and body into plain text."""
    parts: list[str] = []
    for tag in ("abstract", "body"):
        node = article.find(f".//{tag}")
        if node is not None:
            parts.append(" ".join(node.itertext()))
    text = "\n\n".join(parts)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def parse_articles(xml_bytes: bytes) -> list[dict]:
    """Parse JATS XML into per-article records, keeping only redistributable ones."""
    root = ET.fromstring(xml_bytes)
    records: list[dict] = []
    for article in [root] if root.tag == "article" else root.findall(".//article"):
        pmcid = None
        for article_id in article.findall(".//article-id"):
            if article_id.get("pub-id-type") in {"pmcid", "pmc"}:
                identifier = (article_id.text or "").strip().upper()
                match = re.fullmatch(r"(?:PMC)?([0-9]+)", identifier)
                pmcid = f"PMC{match[1]}" if match else None
                break
        title_node = article.find(".//article-title")
        title = " ".join(title_node.itertext()).strip() if title_node is not None else ""
        licence_url = extract_licence(article)
        text = extract_text(article)
        records.append(
            {
                "pmcid": pmcid,
                "title": title,
                "licence": licence_url,
                "acceptable": licence_is_acceptable(licence_url),
                "text": text,
            }
        )
    return records


def corpus_files(target_dir: Path) -> list[Path]:
    """Every document in the corpus directory that ingestion would pick up."""
    return sorted([*target_dir.glob("*.txt"), *target_dir.glob("*.pdf")])


def load_existing_manifest(target_dir: Path) -> dict:
    """Read an existing corpus manifest, or return an empty skeleton."""
    path = target_dir / CORPUS_MANIFEST
    if not path.exists():
        return {"documents": [], "skipped": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"documents": [], "skipped": []}


def write_corpus(records: list[dict], target_dir: Path) -> dict:
    """Write accepted documents and a corpus manifest. Returns the manifest dict.

    The manifest describes the **whole corpus directory**, not only this invocation.
    Corpora are built incrementally — several ``--query`` or ``--pmcid`` runs into the
    same directory — and ingestion globs every ``.txt``/``.pdf`` it finds. An earlier
    version of this function replaced the manifest with only the current batch, so a
    directory holding three documents could carry a manifest claiming one, and the
    ``corpus_manifest_sha256`` recorded in a run manifest would then misdescribe the
    corpus that was actually evaluated.

    Entries for documents that no longer exist on disk are dropped; entries for files
    present but never fetched by this script are recorded as ``untracked`` so they are
    visible rather than silently included.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    previous = load_existing_manifest(target_dir)
    # Keep prior entries whose files still exist; this batch overrides by filename.
    entries = [
        entry
        for entry in previous.get("documents", [])
        if re.fullmatch(r"PMC[0-9]+\.txt", entry["filename"])
        and (target_dir / entry["filename"]).is_file()
        and not (target_dir / entry["filename"]).is_symlink()
    ]
    skipped = []

    for record in records:
        if not re.fullmatch(r"PMC[0-9]+", record.get("pmcid") or ""):
            skipped.append({"pmcid": None, "reason": "Invalid or missing PMC identifier"})
            continue
        if not record["acceptable"] or not licence_is_acceptable(record["licence"]):
            skipped.append(
                {
                    "pmcid": record["pmcid"],
                    "title": record["title"][:120],
                    "licence": record["licence"],
                    "reason": "licence does not permit redistribution, or is undeclared",
                }
            )
            continue
        if not record["text"] or len(record["text"]) < 500:
            skipped.append(
                {
                    "pmcid": record["pmcid"],
                    "title": record["title"][:120],
                    "licence": record["licence"],
                    "reason": f"extracted text too short ({len(record['text'])} chars)",
                }
            )
            continue

        filename = f"{record['pmcid']}.txt"
        payload = record["text"].encode("utf-8")
        path = target_dir / filename
        if path.is_symlink():
            raise ValueError("Refusing to replace a symlink in the corpus directory.")
        path.write_bytes(payload)
        entries = [e for e in entries if e["filename"] != filename]
        entries.append(
            {
                "filename": filename,
                "pmcid": record["pmcid"],
                "title": record["title"],
                "licence": record["licence"],
                "source_url": f"https://www.ncbi.nlm.nih.gov/pmc/articles/{record['pmcid']}/",
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "bytes": len(payload),
                "sha256": sha256_bytes(payload),
            }
        )

    entries.sort(key=lambda e: e["filename"])
    declared = {e["filename"] for e in entries}
    untracked = [p.name for p in corpus_files(target_dir) if p.name not in declared]

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "PubMed Central Open Access subset via NCBI E-utilities",
        "n_documents": len(entries),
        "n_skipped": len(skipped),
        "n_untracked": len(untracked),
        "documents": entries,
        "skipped": skipped,
        "untracked": untracked,
        "note": (
            "Only CC-licensed or public-domain articles are included. Document text is "
            "not redistributed by this repository; this manifest records how to re-fetch "
            "and verify it. 'untracked' lists documents present in the directory that "
            "this script did not fetch: ingestion will still index them, so a run using "
            "this corpus is only fully traceable when the list is empty."
        ),
    }
    manifest_path = target_dir / CORPUS_MANIFEST
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def corpus_fingerprint(target_dir: Path) -> str | None:
    """SHA-256 over the corpus manifest — a single id for 'which corpus was this'."""
    manifest_path = target_dir / CORPUS_MANIFEST
    if not manifest_path.exists():
        return None
    return sha256_bytes(manifest_path.read_bytes())


def verify_corpus(target_dir: Path) -> int:
    """Re-hash every document and compare against the manifest."""
    manifest_path = target_dir / CORPUS_MANIFEST
    if not manifest_path.exists():
        print(f"No {CORPUS_MANIFEST} in {target_dir}. Nothing to verify.", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures = 0
    sources = manifest["documents"]
    if any(Path(entry["filename"]).name != entry["filename"] for entry in sources):
        print("Corpus manifest contains a non-local filename.", file=sys.stderr)
        return 1
    declared = {entry["filename"] for entry in sources}
    untracked = [p.name for p in corpus_files(target_dir) if p.name not in declared]
    for entry in manifest["documents"]:
        path = target_dir / entry["filename"]
        if not path.is_file() or path.is_symlink():
            print(f"MISSING  {entry['filename']}")
            failures += 1
            continue
        actual = sha256_bytes(path.read_bytes())
        if actual != entry["sha256"]:
            print(
                f"MODIFIED {entry['filename']}\n  expected {entry['sha256']}\n  actual   {actual}"
            )
            failures += 1
        else:
            print(f"OK       {entry['filename']}")
    for name in untracked:
        print(f"UNTRACKED {name}  (present in the corpus but absent from the manifest)")
    print(f"\n{len(manifest['documents']) - failures}/{len(manifest['documents'])} verified.")
    if untracked:
        print(
            f"{len(untracked)} untracked document(s) would be ingested but are not "
            "recorded. The manifest does not describe this corpus, so any run using it "
            "is not fully traceable. Re-fetch into a clean directory, or remove them."
        )
    print(f"Corpus fingerprint: {corpus_fingerprint(target_dir)}")
    return 1 if (failures or untracked) else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--query", help="PMC search query")
    parser.add_argument("--pmcid", action="append", default=[], help="Explicit PMCID (repeatable)")
    parser.add_argument(
        "--sample", action="store_true", help="Fetch the small pinned sample corpus"
    )
    parser.add_argument("--limit", type=int, default=10, help="Max articles for --query")
    parser.add_argument("--out", type=Path, default=config.SAMPLE_PAPERS_DIR)
    parser.add_argument(
        "--verify", action="store_true", help="Verify an existing corpus against its manifest"
    )
    args = parser.parse_args()

    if args.verify:
        return verify_corpus(args.out)

    if args.sample:
        pmc_ids = [p.replace("PMC", "") for p in SAMPLE_PMCIDS]
    elif args.pmcid:
        pmc_ids = [p.replace("PMC", "") for p in args.pmcid]
    elif args.query:
        print(f"Searching PMC for: {args.query!r} (limit {args.limit}) ...")
        try:
            pmc_ids = esearch(args.query, args.limit)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: PMC search failed: {exc}", file=sys.stderr)
            return 1
        if not pmc_ids:
            print("No open-access articles matched. Nothing was written.", file=sys.stderr)
            return 1
    else:
        parser.error("Provide one of --sample, --query or --pmcid (or use --verify).")

    print(f"Fetching {len(pmc_ids)} article(s) from PMC ...")
    try:
        xml_bytes = efetch(pmc_ids)
        time.sleep(0.4)  # stay within NCBI's rate guidance
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: PMC fetch failed: {exc}", file=sys.stderr)
        print("No partial corpus was written.", file=sys.stderr)
        return 1

    records = parse_articles(xml_bytes)
    manifest = write_corpus(records, args.out)

    print(f"\nWrote {manifest['n_documents']} document(s) to {args.out}")
    for entry in manifest["documents"]:
        print(f"  {entry['filename']}  {entry['licence']}\n    {entry['title'][:88]}")
    if manifest["skipped"]:
        print(f"\nSkipped {manifest['n_skipped']} article(s):")
        for entry in manifest["skipped"]:
            print(f"  {entry['pmcid']}: {entry['reason']} (licence={entry['licence']})")
    print(f"\nManifest: {args.out / CORPUS_MANIFEST}")
    print(f"Corpus fingerprint: {corpus_fingerprint(args.out)}")

    if manifest["n_documents"] == 0:
        print("\nNo redistributable documents were obtained. The corpus is empty.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
