#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/5] Checking zero .github/workflows files exist..."
if [ -d ".github/workflows" ] && [ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]; then
  echo "FAIL: .github/workflows files are forbidden (local CI only)." >&2
  find .github/workflows -type f >&2
  exit 1
fi

echo "[2/5] Checking zero external dependencies & zero library unwrap()/expect()..."
if ! python3 - <<'PY'
from pathlib import Path
import re

core_toml = Path("crates/bankdea-core/Cargo.toml").read_text(encoding="utf-8")
m = re.search(r"(?ms)^\[dependencies\]\s*(.*?)(?:^\[|\Z)", core_toml)
if not m:
    raise SystemExit("Missing [dependencies] section in crates/bankdea-core/Cargo.toml")
body = "\n".join(
    line for line in m.group(1).splitlines()
    if line.strip() and not line.strip().startswith("#")
)
if body:
    raise SystemExit(f"crates/bankdea-core/Cargo.toml must have empty [dependencies], found:\n{body}")

cli_toml = Path("crates/bankdea-cli/Cargo.toml").read_text(encoding="utf-8")
m_cli = re.search(r"(?ms)^\[dependencies\]\s*(.*?)(?:^\[|\Z)", cli_toml)
if not m_cli:
    raise SystemExit("Missing [dependencies] section in crates/bankdea-cli/Cargo.toml")
cli_deps = [
    line.strip() for line in m_cli.group(1).splitlines()
    if line.strip() and not line.strip().startswith("#")
]
if len(cli_deps) != 1 or not cli_deps[0].startswith("bankdea-core"):
    raise SystemExit(f"crates/bankdea-cli/Cargo.toml may depend ONLY on bankdea-core, found:\n{cli_deps}")

for src_file in sorted(Path("crates/bankdea-core/src").glob("*.rs")):
    text = src_file.read_text(encoding="utf-8")
    for idx, line in enumerate(text.splitlines(), 1):
        code = line.split("//", 1)[0]
        if re.search(r"\.(unwrap|expect)\s*\(", code):
            raise SystemExit(f"Forbidden unwrap()/expect() in library code {src_file}:{idx}: {line.strip()}")
PY
then
  exit 1
fi

echo "[3/5] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[4/5] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/5] Running full release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "ALL CHECKS PASSED CLEANLY."
