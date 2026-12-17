"""Pull an adjudicator's verdict JSON array out of its subagent transcript.

The agent's final hand-back carries the array as plain text. Scanning the transcript for it
avoids re-typing ~60 KB per block, and only counts are printed so the payload never has to
pass back through the orchestrator's context.
"""

import json
import pathlib
import re
import sys


def candidates(path):
    """Yield every JSON-array-looking span in the transcript, newest first."""
    blobs = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        stack = [row]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)
            elif isinstance(cur, str) and '"verdict"' in cur:
                blobs.append(cur)
    for text in reversed(blobs):
        for m in re.finditer(r"\[\s*\{.*?\}\s*\]", text, re.S):
            yield m.group(0)


def main():
    src, lo, hi, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    want = set(range(lo, hi + 1))

    for blob in candidates(pathlib.Path(src)):
        try:
            rows = json.loads(blob)
        except ValueError:
            continue
        if not isinstance(rows, list) or not rows:
            continue
        if not all(isinstance(r, dict) and "i" in r and "verdict" in r for r in rows):
            continue
        got = {r["i"] for r in rows}
        if got != want:
            continue
        rows.sort(key=lambda r: r["i"])
        pathlib.Path(out).write_text(json.dumps(rows, indent=0) + "\n")
        tally = {}
        for r in rows:
            tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
        print(f"{lo}-{hi}: {len(rows)} verdicts -> {out}")
        for v, c in sorted(tally.items(), key=lambda kv: -kv[1]):
            print(f"    {v:20s} {c}")
        return 0

    print(f"{lo}-{hi}: NO matching array found in {src}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
