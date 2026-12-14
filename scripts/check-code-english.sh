#!/usr/bin/env bash
# scripts/check-code-english.sh -- enforce English-only code files (no CJK).
# Code files (*.h, *.c, *.hpp, *.cpp, *.cu, *.cuh, *.rs, *.sh, *.toml, *.py, Makefile)
# must not contain CJK ideographs, kana, Hangul, or fullwidth punctuation.
# Documentation files (*.md, *.html) are exempt.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="strict"
REF="HEAD"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --strict) MODE="strict"; shift ;;
    --diff) MODE="diff"; if [[ $# -gt 1 && "$2" != -* ]]; then REF="$2"; shift; fi; shift ;;
    -h|--help)
      echo "usage: $0 [--strict | --diff [REF]]"
      exit 0
      ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

python3 - "$REPO_ROOT" "$MODE" "$REF" <<'PY'
import os
import re
import subprocess
import sys

root, mode, ref = sys.argv[1], sys.argv[2], sys.argv[3]
CODE_EXT = (
    ".h", ".c", ".hpp", ".cpp", ".cc", ".cu", ".cuh",
    ".rs", ".sh", ".toml", ".py", ".cmake",
)
CODE_NAMES = ("Makefile", "CMakeLists.txt")
NON_EN = re.compile(r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]")

def is_code_file(rel: str) -> bool:
    base = os.path.basename(rel)
    return rel.endswith(CODE_EXT) or base in CODE_NAMES

def scan_file(rel: str):
    path = os.path.join(root, rel)
    if not os.path.isfile(path):
        return []
    with open(path, "rb") as fh:
        head = fh.read(8192)
        if b"\x00" in head:
            return []
    hits = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for ln, line in enumerate(fh, 1):
            if NON_EN.search(line):
                hits.append((ln, line.strip()[:160]))
    return hits

bad = []
scanned = 0

if mode == "diff":
    probe = subprocess.run(
        ["git", "-C", root, "rev-parse", "--verify", "--quiet", ref + "^{commit}"],
        capture_output=True,
    )
    if probe.returncode != 0:
        print(f"check-code-english: ref {ref!r} is not a commit", file=sys.stderr)
        sys.exit(2)
    diff = subprocess.run(
        ["git", "-C", root, "-c", "core.quotePath=false", "diff", "--unified=0", "--no-color", ref],
        capture_output=True,
    )
    cur = None
    for raw in diff.stdout.split(b"\n"):
        line = raw.decode("utf-8", "replace")
        if line.startswith("+++ "):
            p = line[4:].strip().strip('"')
            cur = p[2:] if p.startswith("b/") else p
        elif line.startswith("+") and not line.startswith("+++"):
            if cur and is_code_file(cur) and NON_EN.search(line[1:]):
                bad.append((cur, 0, line[1:].strip()[:160]))
    others = subprocess.run(
        ["git", "-C", root, "ls-files", "--others", "--exclude-standard", "-z"],
        capture_output=True,
    ).stdout
    for raw in others.split(b"\x00"):
        if not raw:
            continue
        rel = raw.decode("utf-8", "replace")
        if not is_code_file(rel):
            continue
        scanned += 1
        for ln, txt in scan_file(rel):
            bad.append((rel, ln, txt))
else:
    tracked = subprocess.run(
        ["git", "-C", root, "ls-files", "-z"], capture_output=True
    ).stdout.split(b"\x00")
    untracked = subprocess.run(
        ["git", "-C", root, "ls-files", "--others", "--exclude-standard", "-z"],
        capture_output=True,
    ).stdout.split(b"\x00")
    all_files = sorted(
        set(
            raw.decode("utf-8", "replace")
            for raw in tracked + untracked
            if raw
        )
    )
    for rel in all_files:
        if not is_code_file(rel):
            continue
        scanned += 1
        for ln, txt in scan_file(rel):
            bad.append((rel, ln, txt))

print(f"CHECK-CODE-ENGLISH ({mode}): scanned_code_files={scanned} hits={len(bad)}")
for rel, ln, txt in bad[:50]:
    print(f"  HIT {rel}:{ln}: {txt}")
if bad:
    print("result: CODE_ENGLISH_FAIL")
    sys.exit(1)
print("result: CODE_ENGLISH_OK")
PY
