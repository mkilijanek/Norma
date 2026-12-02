//go:build linux

package tool

import (
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
)

// Required mode against a real kernel. Skipped unless a delegated cgroup v2 with
// the memory controller is available; run them as described above
// TestCgroupKernelKillsAllocator (systemd-run --user -p Delegate=yes
// -p DelegateSubgroup=sup). CI runners normally skip them, so a green CI run says
// nothing about kernel enforcement.

func requiredKernelManager(t *testing.T, cap string) *Manager {
	t.Helper()
	if testing.Short() {
		t.Skip("spawns a process")
	}
	t.Setenv(memCapEnv, cap)
	m, err := NewManagerWithOptions("req-kernel-"+strconv.Itoa(os.Getpid())+"-"+t.Name(), ManagerOptions{RequireResourceControl: true})
	if err != nil {
		t.Skipf("no usable cgroup tier on this host: %v", err)
	}
	t.Cleanup(m.Cleanup)
	if m.cgroups.ensure() == "" {
		t.Skip("no delegated cgroup v2 with the memory controller on this host")
	}
	if !kernelHasCloneIntoCgroup() {
		t.Skip("kernel < 5.7 has no CLONE_INTO_CGROUP")
	}
	return m
}

// Positive run: the command executes inside its own group, finishes normally, and
// the group and the manager's group are removed afterwards.
func TestRequiredKernelRunsAndCleansUp(t *testing.T) {
	m := requiredKernelManager(t, "300M")
	task, err := m.Spawn(SpawnSpec{Command: "echo hi; cat /proc/self/cgroup", Kind: KindBash, WorkingDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if task.cg == nil {
		t.Fatal("required mode started a task without a cgroup")
	}
	<-task.done
	info, _ := m.Get(task.ID)
	out, _ := m.Output(task.ID, 0)
	if info.Status != TaskCompleted || info.KillReason != "" || !strings.Contains(out, "hi") || !strings.Contains(out, "/norma-") {
		t.Fatalf("status=%s reason=%q out=%q", info.Status, info.KillReason, out)
	}
	if _, err := os.Stat(task.cg.dir); !os.IsNotExist(err) {
		t.Errorf("group %s should be gone after the task exits", task.cg.dir)
	}
	mgr := m.cgroups.mgr
	m.Cleanup()
	if _, err := os.Stat(mgr); !os.IsNotExist(err) {
		t.Errorf("manager group %s should be gone after Cleanup", mgr)
	}
}

// Cancellation: Kill takes down the whole group, including a process that left
// the process group, and the group is removed.
func TestRequiredKernelKillTakesDownGroup(t *testing.T) {
	m := requiredKernelManager(t, "300M")
	pidFile := t.TempDir() + "/escapee.pid"
	// The escapee calls setsid, so only the cgroup (not the process group) reaches it.
	task, err := m.Spawn(SpawnSpec{Command: "setsid sleep 300 & echo $! > " + pidFile + "; sleep 300", Kind: KindBash, WorkingDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	var pid int
	for i := 0; i < 100 && pid == 0; i++ {
		if b, err := os.ReadFile(pidFile); err == nil {
			pid, _ = strconv.Atoi(strings.TrimSpace(string(b)))
		}
		time.Sleep(50 * time.Millisecond)
	}
	if pid == 0 {
		t.Fatal("escapee did not start")
	}
	start := time.Now()
	m.Kill(task.ID)
	select {
	case <-task.done:
	case <-time.After(10 * time.Second):
		t.Fatal("Kill did not end the task")
	}
	for i := 0; i < 100; i++ {
		if _, err := os.Stat("/proc/" + strconv.Itoa(pid)); os.IsNotExist(err) {
			t.Logf("task and setsid escapee gone %v after Kill", time.Since(start).Round(time.Millisecond))
			if _, err := os.Stat(task.cg.dir); err == nil {
				time.Sleep(200 * time.Millisecond)
			}
			if _, err := os.Stat(task.cg.dir); !os.IsNotExist(err) {
				t.Errorf("group %s still present after Kill", task.cg.dir)
			}
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("setsid escapee %d survived Kill", pid)
}

// The kernel limit applies in required mode (sampler off, so only the kernel can
// stop the allocator).
func TestRequiredKernelKillsAllocator(t *testing.T) {
	m := requiredKernelManager(t, "150M")
	m.guard = nil
	exe, _ := os.Executable()
	task, err := m.Spawn(SpawnSpec{Command: "NORMA_TEST_ALLOC_MB=400 exec " + exe, Kind: KindBash, WorkingDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-task.done:
	case <-time.After(15 * time.Second):
		t.Fatal("kernel did not stop the task within 15s")
	}
	info, _ := m.Get(task.ID)
	if info.Status != TaskFailed || !strings.Contains(info.KillReason, "enforced by the kernel") {
		t.Fatalf("status=%s reason=%q", info.Status, info.KillReason)
	}
	t.Log(info.KillReason)
}
