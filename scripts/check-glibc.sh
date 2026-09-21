#!/usr/bin/env bash
# Refuse artifacts requiring a newer libc than Ubuntu 22.04 provides.
set -euo pipefail

binary=${1:?Usage: check-glibc.sh BINARY}
baseline=2.35

# Inspect ELF version requirements, including weak references: the loader can
# reject a missing symbol version before main() even when the symbol is weak.
requirements=$(LC_ALL=C readelf --version-info -- "$binary")
versions=$(printf '%s\n' "$requirements" | sed -n 's/.*Name: GLIBC_\([0-9][0-9.]*\).*/\1/p' | sort -Vu)
if [[ -z "$versions" ]]; then
  echo "No GLIBC version requirements found in $binary" >&2
  exit 1
fi
newest=$(printf '%s\n' "$versions" | tail -n 1)
highest=$(printf '%s\n' "$baseline" "$newest" | sort -V | tail -n 1)
if [[ "$highest" != "$baseline" ]]; then
  echo "$binary requires GLIBC_$newest; Ubuntu 22.04 provides glibc $baseline" >&2
  exit 1
fi
printf 'GLIBC requirements verified: highest %s, baseline %s\n' "$newest" "$baseline"
