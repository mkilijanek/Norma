#!/usr/bin/env bash
# Check mcp.Client against a real MCP server: the npm reference server
# @modelcontextprotocol/server-everything, in the legacy, auto and modern eras.
# Manual, never part of CI: it needs Node 22.23.4+ (same as scripts/mcp-inspect.sh),
# the network and npm, and it runs code downloaded from npm.
#
#   scripts/mcp-reference-check.sh
#
# MCP_REFERENCE_VERSION overrides the pinned server version. The server is installed
# with --ignore-scripts into a fresh temporary directory that is removed afterwards;
# it runs as you with your environment, like any local stdio server (see the README).
# Exit status: 0 all checks passed, 1 a check failed, 2 the setup failed.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
pkg="@modelcontextprotocol/server-everything@${MCP_REFERENCE_VERSION:-2.4.0}"

"$root/scripts/mcp-inspect.sh" --check-only >/dev/null || exit 2
command -v npm >/dev/null || { echo "mcp-reference-check: npm not found" >&2; exit 2; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(cd "$tmp" && npm init -y >/dev/null && npm install --ignore-scripts --no-audit --no-fund --loglevel=error "$pkg") || exit 2

entry="$tmp/node_modules/@modelcontextprotocol/server-everything/dist/index.js"
[[ -f $entry ]] || { echo "mcp-reference-check: $entry is missing" >&2; exit 2; }
echo "server: $pkg"
cd "$root" && go run scripts/mcp-reference-check.go "$entry"
