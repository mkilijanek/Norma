//go:build !windows

package mcp

import (
	"os"
	"strconv"
	"strings"
	"syscall"
)

// processAlive reports whether pid is a running process. A zombie (killed but
// not yet reaped, for instance in a container whose init does not reap) counts
// as dead.
func processAlive(pid int) bool {
	if syscall.Kill(pid, 0) != nil {
		return false
	}
	if b, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat"); err == nil {
		if i := strings.LastIndexByte(string(b), ')'); i >= 0 && i+2 < len(b) && b[i+2] == 'Z' {
			return false
		}
	}
	return true
}

func syscallKill(pid int) { _ = syscall.Kill(pid, syscall.SIGKILL) }
