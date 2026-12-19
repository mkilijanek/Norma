// Package hostplan is opt-in, host-side planning for a llama.cpp
// `llama-server` that the host runs next to Norma (NCE-007 to NCE-010,
// docs/adr/0002-native-ggml-backend-isolation.md).
//
// It is pure Go and stdlib only. It never launches, signals or execs a
// process, never loads or downloads a model, and never touches a device. It
// only checks and computes what the host declares:
//
//   - Budget is a RAM/VRAM accountant: per-device capacity minus a fixed
//     workspace reservation, all-or-nothing reservations, and a typed
//     over-budget error. It never shrinks a request, changes a precision or
//     moves anything to another device to make it fit.
//   - KVCacheBytes and MaxContext compute the size of a standard-attention
//     KV cache from a declared model shape and cache types. The result is a
//     formula, not a measurement of a running server.
//   - Simulate replays a mixture-of-experts router trace (for example one
//     from SyntheticTrace) against a bounded LRU, LFU or static expert cache
//     and reports hits and misses. It never changes which experts a token
//     uses. PlanExpertOffload and ExpertOverrideArgs turn a VRAM budget into
//     llama-server's per-block expert placement flags (--n-cpu-moe,
//     --override-tensor).
//
// Every number this package produces is derived from host-declared inputs.
// Nothing in it has been measured on real hardware or checked against a
// pinned llama.cpp build; see the README section "llama.cpp host planning".
package hostplan
