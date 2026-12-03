"""Explicit-owner JSONL import. Dry-run by default; preserves source bytes and old verdicts."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pretrade.auth import JWTVerifier
from src.pretrade.domain import canonical
from src.pretrade.repository import PostgresRepository


def inspect_source(path):
    source = path.read_bytes()
    records = []
    for line, text in enumerate(source.decode("utf-8").splitlines(), 1):
        if not text.strip():
            continue
        record = json.loads(text)
        canonical(record)
        if not isinstance(record, dict) or not {"decision", "evaluation", "saved_at"} <= set(record):
            raise ValueError(f"Invalid legacy record on line {line}; nothing imported")
        records.append((line, record))
    return hashlib.sha256(source).hexdigest(), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--confirm-own-records", action="store_true", help="Attest this file belongs to the authenticated identity")
    args = parser.parse_args()
    source_hash, records = inspect_source(args.source)
    if not args.apply:
        print(json.dumps({"dry_run": True, "records": len(records), "source_sha256": source_hash}))
        return
    if not args.confirm_own_records:
        parser.error("--apply requires --confirm-own-records; ownership cannot be inferred")
    verifier = JWTVerifier(os.environ["THESISBOARD_OIDC_ISSUER"], os.environ["THESISBOARD_OIDC_AUDIENCE"], os.environ["THESISBOARD_OIDC_JWKS_URL"])
    principal = verifier.verify(os.environ["THESISBOARD_IMPORT_TOKEN"])
    count = PostgresRepository(os.environ["THESISBOARD_PRIVATE_DATABASE_URL"]).import_legacy(principal.user_id, source_hash, records)
    print(json.dumps({"inserted": count, "source_preserved": True}))


if __name__ == "__main__":
    main()
