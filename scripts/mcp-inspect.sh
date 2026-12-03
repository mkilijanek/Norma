#!/usr/bin/env bash
# Run the MCP Inspector CLI against a stdio MCP server, to compare what a server
# really answers with what the SDK's mcp.Client reports (tools/list, tools/call,
# initialize). Diagnostics only: nothing in the SDK or its tests depends on it.
#
#   scripts/mcp-inspect.sh [--era legacy|auto|modern] [-e KEY=VALUE]... -- COMMAND [ARGS...] [-- --method METHOD ...]
#   scripts/mcp-inspect.sh --check-only          # only verify the Node version
#
# Example:
#   scripts/mcp-inspect.sh -- node build/index.js -- --method tools/list
#
# Notes (https://modelcontextprotocol.io/docs/2026-07-28/tools/inspector):
#   - needs Node.js 22.23.4+, 24.22.1+ or 26.12.1+ and downloads a pinned version of the
#     package with npx (MCP_INSPECTOR_VERSION overrides it);
#   - the Inspector gives the server only a short environment allowlist plus -e values;
#   - a stdio server runs as you: wrap an untrusted one, for example
#     scripts/mcp-inspect.sh -- docker run -i --rm --network none IMAGE -- --method tools/list;
#   - output is JSON (--format json); exit 5 means the tool reported isError.
set -euo pipefail

node_ok() { # node_ok vMAJOR.MINOR.PATCH
  local v=${1#v} major minor patch
  IFS=. read -r major minor patch <<<"$v"
  patch=${patch%%[!0-9]*}
  [[ $major =~ ^[0-9]+$ && $minor =~ ^[0-9]+$ && ${patch:-x} =~ ^[0-9]+$ ]] || return 1
  case $major in
    22) ((minor > 23 || (minor == 23 && patch >= 4))) ;;
    23) return 1 ;;
    24) ((minor > 22 || (minor == 22 && patch >= 1))) ;;
    25) return 1 ;;
    *) ((major > 26 || (major == 26 && (minor > 12 || (minor == 12 && patch >= 1))))) ;;
  esac
}

ver=${MCP_INSPECT_NODE_VERSION:-$(node --version 2>/dev/null || true)}
if ! node_ok "$ver"; then
  echo "mcp-inspect: Node.js 22.23.4+, 24.22.1+ or 26.12.1+ is required (found: ${ver:-none})" >&2
  exit 1
fi
if [[ ${1:-} == --check-only ]]; then
  echo "mcp-inspect: Node.js $ver is supported"
  exit 0
fi

era="" envs=()
while [[ $# -gt 0 && $1 != -- ]]; do
  case $1 in
    --era) era=${2:?--era needs legacy|auto|modern}; shift 2 ;;
    -e) envs+=(-e "${2:?-e needs KEY=VALUE}"); shift 2 ;;
    *) echo "mcp-inspect: unknown option $1" >&2; exit 2 ;;
  esac
done
[[ ${1:-} == -- ]] || { echo "mcp-inspect: expected -- COMMAND [ARGS...] -- --method METHOD" >&2; exit 2; }
shift
case $era in "" | legacy | auto | modern) ;; *) echo "mcp-inspect: --era must be legacy, auto or modern" >&2; exit 2 ;; esac

# The CLI takes the server command from the leading run of arguments (or from
# everything before a "--"); -e, --protocol-era and --format are Inspector options,
# so they go last, where a dash ends the target. The era is passed only when asked
# for: the Inspector's own default is legacy.
opts=(--format json)
[[ -z $era ]] || opts+=(--protocol-era "$era")
# The version is pinned (override with MCP_INSPECTOR_VERSION): this runs code from npm.
pkg=@modelcontextprotocol/inspector@${MCP_INSPECTOR_VERSION:-2.17.0}
exec npx --yes "$pkg" --cli "$@" ${envs[@]+"${envs[@]}"} "${opts[@]}"
