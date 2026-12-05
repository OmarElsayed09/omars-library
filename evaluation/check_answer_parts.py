"""Score required answer fragments in a small bilingual synthetic smoke test."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASES = [
    ("en", "What are the workshop room code and the reference code?", ["K-204", "ORB-17"]),
    ("en", "Give the reference code and the room code.", ["ORB-17", "K-204"]),
    ("ar", "إيه كود قاعة الورشة وإيه الرقم المرجعي؟", ["K-204", "ORB-17"]),
    ("ar", "اكتب كود المرجع وكود القاعة للورشة.", ["ORB-17", "K-204"]),
    ("en", "Who is the workshop instructor?", []),
    ("ar", "إيه اسم مدرب الورشة؟", []),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distractor", action="store_true", help="Index a similar document with conflicting values")
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        root = Path(temporary)
        docs = root / "docs"
        docs.mkdir()
        (docs / "workshop.md").write_text(
            "The workshop room code is K-204. The workshop reference code is ORB-17.\n"
            "كود قاعة الورشة K-204، والكود المرجعي للورشة ORB-17.",
            encoding="utf-8",
        )
        if args.distractor:
            (docs / "other-workshop.md").write_text(
                "The workshop room code is H-912. The reference code is LYN-58. "
                "The workshop instructor is Samir. "
                "كود قاعة الورشة H-912، والكود المرجعي LYN-58، والمدرب سمير.",
                encoding="utf-8",
            )
        os.environ.update(DOCS_DIR=str(docs), DB_DIR=str(root / "index"),
                          CHAT_DB_PATH=str(root / "chat.sqlite3"))
        import api
        api.agent.index_docs()
        with TestClient(api.app) as client:
            for language, question, expected in CASES:
                chat = client.post("/api/chats").json()["id"]
                response = client.post(f"/api/chats/{chat}/messages", json={
                    "message": question, "source": "workshop.md", "language": language,
                })
                response.raise_for_status()
                result = response.json()
                answer = result["answer"]
                matched = [part for part in expected if part.casefold() in answer.casefold()]
                rows.append({"language": language, "question": question, "expected_parts": expected,
                             "matched_parts": matched, "answer": answer,
                             "retrieved_sources": len(result["sources"]),
                             "source_scope_ok": bool(result["sources"]) and all(
                                 source["source"] == "workshop.md" for source in result["sources"]
                             ),
                             "distractor_terms_found": [
                                 term for term in ("H-912", "LYN-58", "Samir", "سمير")
                                 if args.distractor and term.casefold() in answer.casefold()
                             ]})
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
