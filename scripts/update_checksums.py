"""Refresh SHA256SUMS after intentional changes to committed release files."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
excluded = {"outputs", "__pycache__", ".git", ".freebuff", ".venv", "venv"}
files = [p for p in ROOT.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
         and not any(part in excluded for part in p.relative_to(ROOT).parts)
         and not (p.suffix == ".mat" and "reference" in p.relative_to(ROOT).parts)]
(ROOT / "SHA256SUMS").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest() + "  " +
    p.relative_to(ROOT).as_posix() + "\n" for p in sorted(files)), encoding="utf-8", newline="\n")
print(f"Recorded {len(files)} release files")
