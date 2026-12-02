#!/usr/bin/env bash
# consumer-parity.sh: prove a downstream module resolves the same dependencies
# as this repository does.
#
# Go ignores `replace` directives in dependency modules, so anything this go.mod
# replaces would silently differ for a consumer. This script builds a throwaway
# consumer module OUTSIDE the checkout (no go.work, no replace except the SDK
# itself, which stands in for "the released SDK"), then checks that
#   1. every module the SDK's own graph selects resolves to the same version,
#   2. every go.sum hash the SDK records for those versions is also in the
#      consumer's go.sum (same bytes, verified by the checksum database),
#   3. the consumer builds and vets, and govulncheck finds nothing.
# Usage: scripts/consumer-parity.sh [sdk-dir] [module@version]
#   sdk-dir         checkout to test (default: the repository root)
#   module@version  consume a published version instead of the checkout
set -euo pipefail

sdk="$(cd "${1:-$(dirname "$0")/..}" && pwd)"
published="${2:-}"
modpath="$(cd "$sdk" && go list -m)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

unset GOFLAGS GOWORK
export GOWORK=off

# Packages of the SDK, imported blank so the consumer needs all dependencies.
mapfile -t pkgs < <(cd "$sdk" && go list ./... | grep -v '/examples/')

mkdir -p "$work/consumer"
cd "$work/consumer"
go mod init example.com/consumer >/dev/null 2>&1
{
  echo "package main"
  echo "import ("
  for p in "${pkgs[@]}"; do
    case "$p" in */internal/*|*/cmd/*) continue;; esac
    echo "	_ \"$p\""
  done
  echo ")"
  echo "func main() {}"
} > main.go

if [ -n "$published" ]; then
  go get "$published" >/dev/null
else
  go mod edit -require "$modpath@v0.0.0" -replace "$modpath=$sdk"
fi
go mod tidy >/dev/null

# 1. same module versions
(cd "$sdk" && go list -m -f '{{.Path}} {{.Version}}' all | grep -v "^$modpath ") | sort > "$work/sdk.mods"
go list -m -f '{{.Path}} {{.Version}}' all | grep -v "^$modpath " | sort > "$work/consumer.mods"
status=0
while read -r path ver; do
  [ -z "$ver" ] && continue
  got="$(awk -v p="$path" '$1==p {print $2}' "$work/consumer.mods")"
  if [ "$got" != "$ver" ]; then
    echo "MISMATCH: $path sdk=$ver consumer=${got:-<absent>}"; status=1
  fi
done < "$work/sdk.mods"

# 2. same go.sum hashes for those versions
while read -r path ver; do
  [ -z "$ver" ] && continue
  while read -r line; do
    grep -qxF "$line" go.sum || { echo "HASH MISSING in consumer go.sum: $line"; status=1; }
  done < <(grep -F "$path $ver" "$sdk/go.sum" || true)
done < "$work/sdk.mods"

# 3. build, vet, vulnerabilities
go build ./... && go vet ./... || status=1
if command -v govulncheck >/dev/null 2>&1; then
  govulncheck ./... || status=1
fi

if [ "$status" -eq 0 ]; then
  echo "consumer parity OK: $(wc -l < "$work/sdk.mods") modules identical in version and hash"
fi
exit "$status"
