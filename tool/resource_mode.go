package tool

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"sync/atomic"
)

// ResourceEnforcementEnv selects the resource enforcement mode: "best-effort"
// (the default) or "required". Any other non-empty value is an error rather than
// a silent fallback to best-effort. A value of "required" can only strengthen
// what the host configured in code, never weaken it.
const ResourceEnforcementEnv = "NORMA_RESOURCE_ENFORCEMENT"

// ErrResourceControl is wrapped by every refusal caused by required resource
// enforcement: a command was not started because a mandatory memory control could
// not be established.
var ErrResourceControl = errors.New("required resource enforcement could not be established")

// ResourceEnforcer is an optional capability of an ExecBackend. A backend that
// returns true from EnforcesMemoryLimit promises to enforce ExecSpec.MemoryLimit
// on the command and everything it starts, at the backend's own boundary (the VM
// or container runtime), not by sampling from inside the guest. The SDK cannot
// verify the promise; it only refuses to run under required enforcement with a
// backend that does not make it.
type ResourceEnforcer interface {
	EnforcesMemoryLimit() bool
}

// ResourceControlRequired resolves the effective mode from the host's explicit
// setting and the environment.
func ResourceControlRequired(explicit bool) (bool, error) {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(ResourceEnforcementEnv))) {
	case "":
		return explicit, nil
	case "best-effort", "besteffort", "best_effort":
		return explicit, nil
	case "required":
		return true, nil
	}
	return false, fmt.Errorf("%s=%q: want \"best-effort\" or \"required\"", ResourceEnforcementEnv, os.Getenv(ResourceEnforcementEnv))
}

// requiredFor reports whether resource enforcement is mandatory for this call:
// the host's flag on the ToolContext, or NORMA_RESOURCE_ENFORCEMENT=required. An
// unparseable environment value is an error the caller must treat as a refusal,
// never as best-effort. Every routing decision uses this, so the environment
// switch cannot be bypassed by a path that only looks at the flag.
func requiredFor(tc *ToolContext) (bool, error) {
	return ResourceControlRequired(tc != nil && tc.RequireResources)
}

// resourcesRequired is requiredFor for callers that cannot refuse: a parse error
// counts as required (the stricter reading).
func resourcesRequired(tc *ToolContext) bool {
	req, err := requiredFor(tc)
	return req || err != nil
}

// checkRequiredResources verifies, at construction, what can be known statically.
// Setup that happens lazily (the cgroup group is created on first use) is checked
// again by every Spawn.
func checkRequiredResources(backend ExecBackend) (memPolicy, error) {
	if backend != nil {
		if re, ok := backend.(ResourceEnforcer); !ok || !re.EnforcesMemoryLimit() {
			return memPolicy{}, fmt.Errorf("%w: the execution backend does not declare that it enforces a memory limit (ResourceEnforcer); a guest-side sampler is not a host control", ErrResourceControl)
		}
		pol := loadMemPolicy(newProcSource())
		if pol.PerTask == 0 {
			// ExecSpec.MemoryLimit == 0 means "not required", so a zero limit would
			// turn required mode into a no-op at the backend.
			return memPolicy{}, fmt.Errorf("%w: no memory limit can be derived to pass to the backend (NORMA_TASK_MEM_CAP=off or unknown host memory budget)", ErrResourceControl)
		}
		return pol, nil
	}
	pol := loadMemPolicy(newProcSource())
	if _, err := probeCgroupTier(pol); err != nil {
		return memPolicy{}, fmt.Errorf("%w: %v", ErrResourceControl, err)
	}
	return pol, nil
}

// requiredSync is the process-wide manager behind Bash when resource enforcement
// is required and the session has no usable manager of its own (a subagent, or
// background tasks disabled). It is separate from syncShared so a best-effort
// manager can never satisfy required mode.
var (
	reqSyncMu     sync.Mutex
	reqSyncShared *Manager
	reqSeq        atomic.Int64
)

func requiredSyncManager(backend ExecBackend) (*Manager, error) {
	if backend != nil {
		// One short-lived foreground manager per call, as for backend Bash.
		return NewManagerWithOptions(fmt.Sprintf("req-%d-%d", os.Getpid(), reqSeq.Add(1)), ManagerOptions{Backend: backend, ForegroundOnly: true, RequireResourceControl: true})
	}
	reqSyncMu.Lock()
	defer reqSyncMu.Unlock()
	if reqSyncShared != nil {
		if err := reqSyncShared.ensureDir(); err != nil {
			return nil, err
		}
		return reqSyncShared, nil
	}
	m, err := NewManagerWithOptions(fmt.Sprintf("req-%d", os.Getpid()), ManagerOptions{ForegroundOnly: true, RequireResourceControl: true})
	if err != nil {
		return nil, err
	}
	reqSyncShared = m
	return m, nil
}
