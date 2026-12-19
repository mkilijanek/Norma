package hostplan

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"path"
	"slices"
	"strconv"
	"strings"
)

// Topology discovery and NUMA-aware placement (NCE-010).
//
// ReadTopology reads Linux sysfs and procfs through an fs.FS rooted at "/"
// (os.DirFS("/") on a real host, an fstest.MapFS in tests). It only reads a
// bounded number of small files, never writes, never runs a command (no
// nvidia-smi, no lspci) and needs no privilege. Anything missing or malformed
// is reported as unknown, never guessed.
//
// sysfs does not report the memory of NVIDIA GPUs, does not say whether two
// GPUs can access each other's memory, and does not tell which CUDA or Vulkan
// device index a PCI address gets. VRAM sizes, peer access and device names
// therefore come from the host; GPUs never share one memory budget.

// Discovery bounds.
const (
	maxSysfsFile = 64 << 10 // bytes read from one file
	maxNodes     = 1024     // NUMA nodes
	maxPCI       = 4096     // PCI devices
	maxCPUs      = 1 << 16  // CPUs in one list
)

// NUMANode is one NUMA node.
type NUMANode struct {
	ID int
	// CPUs lists the node's CPUs (its cpulist); empty for a memory-only node.
	CPUs []int
	// MemTotal is the node's memory in bytes, 0 if unknown.
	MemTotal int64
}

// PCIDevice is one PCI function as sysfs describes it.
type PCIDevice struct {
	// Address is the PCI address, e.g. "0000:05:00.0".
	Address string
	// Class is the 24-bit class code, e.g. 0x030000 for a VGA controller.
	Class          uint32
	Vendor, Device uint16
	// NUMANode is the node the device is attached to, -1 if unknown (as on
	// single-node machines).
	NUMANode int
	// LocalCPUs are the CPUs close to the device (local_cpulist).
	LocalCPUs []int
	// Link speeds as sysfs reports them (e.g. "8.0 GT/s PCIe") and widths in
	// lanes; "" and 0 when unknown. The current link of an idle GPU is often
	// trained down; it is a snapshot, not a capability.
	LinkSpeed, MaxLinkSpeed string
	LinkWidth, MaxLinkWidth int
}

// IsGPU reports whether the device is a display controller (PCI base class
// 0x03: VGA, XGA or 3D controller).
func (d PCIDevice) IsGPU() bool { return d.Class>>16 == 0x03 }

// Topology is what ReadTopology found, sorted by node ID and PCI address.
type Topology struct {
	Nodes []NUMANode
	PCI   []PCIDevice
	// MemTotal is the host's memory in bytes (/proc/meminfo), 0 if unknown.
	MemTotal int64
}

// GPUs returns the display-class PCI devices in address order.
func (t Topology) GPUs() []PCIDevice {
	var out []PCIDevice
	for _, d := range t.PCI {
		if d.IsGPU() {
			out = append(out, d)
		}
	}
	return out
}

// ReadTopology reads NUMA nodes from sys/devices/system/node, PCI devices from
// sys/bus/pci/devices and the memory total from proc/meminfo, all relative to
// fsys (rooted at "/"). A missing directory yields no entries; it fails only
// when a bound is exceeded.
func ReadTopology(fsys fs.FS) (Topology, error) {
	var t Topology
	if n, ok := meminfoTotal(fsys, "proc/meminfo", "MemTotal:"); ok {
		t.MemTotal = n
	}

	nodes, _ := fs.ReadDir(fsys, "sys/devices/system/node")
	for _, e := range nodes {
		id, ok := strings.CutPrefix(e.Name(), "node")
		n, err := strconv.Atoi(id)
		if !ok || err != nil || n < 0 || strconv.Itoa(n) != id {
			continue
		}
		if len(t.Nodes) == maxNodes {
			return Topology{}, fmt.Errorf("hostplan: more than %d NUMA nodes", maxNodes)
		}
		dir := path.Join("sys/devices/system/node", e.Name())
		node := NUMANode{ID: n}
		node.CPUs, _ = readCPUList(fsys, path.Join(dir, "cpulist"))
		if m, ok := meminfoTotal(fsys, path.Join(dir, "meminfo"), "MemTotal:"); ok {
			node.MemTotal = m
		}
		t.Nodes = append(t.Nodes, node)
	}
	slices.SortFunc(t.Nodes, func(a, b NUMANode) int { return a.ID - b.ID })

	devs, _ := fs.ReadDir(fsys, "sys/bus/pci/devices")
	if len(devs) > maxPCI {
		return Topology{}, fmt.Errorf("hostplan: more than %d PCI devices", maxPCI)
	}
	for _, e := range devs {
		dir := path.Join("sys/bus/pci/devices", e.Name())
		cls, ok := readHex(fsys, path.Join(dir, "class"), 24)
		if !ok {
			continue // not a PCI function directory
		}
		d := PCIDevice{Address: e.Name(), Class: uint32(cls), NUMANode: -1}
		if v, ok := readHex(fsys, path.Join(dir, "vendor"), 16); ok {
			d.Vendor = uint16(v)
		}
		if v, ok := readHex(fsys, path.Join(dir, "device"), 16); ok {
			d.Device = uint16(v)
		}
		if s, ok := readSmall(fsys, path.Join(dir, "numa_node")); ok {
			if n, err := strconv.Atoi(s); err == nil && n >= 0 && n < maxNodes {
				d.NUMANode = n
			}
		}
		d.LocalCPUs, _ = readCPUList(fsys, path.Join(dir, "local_cpulist"))
		d.LinkSpeed, _ = readSmall(fsys, path.Join(dir, "current_link_speed"))
		d.MaxLinkSpeed, _ = readSmall(fsys, path.Join(dir, "max_link_speed"))
		d.LinkWidth = readInt(fsys, path.Join(dir, "current_link_width"))
		d.MaxLinkWidth = readInt(fsys, path.Join(dir, "max_link_width"))
		t.PCI = append(t.PCI, d)
	}
	slices.SortFunc(t.PCI, func(a, b PCIDevice) int { return strings.Compare(a.Address, b.Address) })
	return t, nil
}

// readSmall reads a file of at most maxSysfsFile bytes and trims it. A larger
// or unreadable file is unknown.
func readSmall(fsys fs.FS, name string) (string, bool) {
	f, err := fsys.Open(name)
	if err != nil {
		return "", false
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, maxSysfsFile+1))
	if err != nil || len(raw) > maxSysfsFile {
		return "", false
	}
	return strings.TrimSpace(string(raw)), true
}

func readHex(fsys fs.FS, name string, bits int) (uint64, bool) {
	s, ok := readSmall(fsys, name)
	if !ok {
		return 0, false
	}
	v, err := strconv.ParseUint(strings.TrimPrefix(s, "0x"), 16, bits)
	return v, err == nil
}

func readInt(fsys fs.FS, name string) int {
	s, ok := readSmall(fsys, name)
	if !ok {
		return 0
	}
	n, err := strconv.Atoi(s)
	if err != nil || n < 0 {
		return 0
	}
	return n
}

func readCPUList(fsys fs.FS, name string) ([]int, bool) {
	s, ok := readSmall(fsys, name)
	if !ok {
		return nil, false
	}
	cpus, err := ParseCPUList(s)
	return cpus, err == nil
}

// ParseCPUList parses a Linux CPU list such as "0-3,8,10-11" into sorted,
// distinct CPU numbers. An empty list is valid. It fails on malformed input
// or more than 65536 CPUs.
func ParseCPUList(s string) ([]int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, nil
	}
	var out []int
	for _, part := range strings.Split(s, ",") {
		lo, hi, isRange := strings.Cut(part, "-")
		a, err := strconv.Atoi(lo)
		if err != nil || a < 0 {
			return nil, fmt.Errorf("hostplan: bad CPU list %q", s)
		}
		b := a
		if isRange {
			if b, err = strconv.Atoi(hi); err != nil || b < a {
				return nil, fmt.Errorf("hostplan: bad CPU list %q", s)
			}
		}
		if b-a >= maxCPUs-len(out) { // b-a cannot overflow; b-a+1 could
			return nil, fmt.Errorf("hostplan: CPU list has more than %d CPUs", maxCPUs)
		}
		for c := a; c <= b; c++ {
			out = append(out, c)
		}
	}
	slices.Sort(out)
	return slices.Compact(out), nil
}

// FormatCPUList renders CPUs (any order, duplicates allowed) as a compact
// Linux CPU list.
func FormatCPUList(cpus []int) string {
	c := slices.Clone(cpus)
	slices.Sort(c)
	c = slices.Compact(c)
	var b strings.Builder
	for i := 0; i < len(c); {
		j := i
		for j+1 < len(c) && c[j+1] == c[j]+1 {
			j++
		}
		if b.Len() > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(c[i]))
		if j > i {
			b.WriteByte('-')
			b.WriteString(strconv.Itoa(c[j]))
		}
		i = j + 1
	}
	return b.String()
}

// meminfoTotal returns the "<key> N kB" value of a meminfo file in bytes. Node
// meminfo lines carry a "Node N " prefix.
func meminfoTotal(fsys fs.FS, name, key string) (int64, bool) {
	s, ok := readSmall(fsys, name)
	if !ok {
		return 0, false
	}
	sc := bufio.NewScanner(bytes.NewReader([]byte(s)))
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		for i := 0; i+1 < len(f); i++ {
			if f[i] != key {
				continue
			}
			n, err := strconv.ParseInt(f[i+1], 10, 64)
			if err != nil || n < 0 {
				return 0, false
			}
			if i+2 < len(f) && f[i+2] == "kB" {
				if n > math.MaxInt64/1024 {
					return 0, false
				}
				n *= 1024
			}
			return n, true
		}
	}
	return 0, false
}

// GPUBinding names the llama-server device that runs on a PCI GPU.
type GPUBinding struct {
	// Device is the llama-server device name, e.g. "CUDA0".
	Device string
	// Address is the GPU's PCI address.
	Address string
}

// ErrUnknownGPU reports a binding to a PCI address that is not a GPU in the
// topology.
var ErrUnknownGPU = errors.New("hostplan: no such GPU in topology")

// NUMAPlan is where a llama-server's threads and host memory should live.
type NUMAPlan struct {
	// Node is the chosen NUMA node, -1 for no binding (one node or no NUMA
	// information).
	Node int
	// CPUs are the chosen node's CPUs.
	CPUs []int
	// Local reports that every bound GPU is attached to Node. False means a
	// fallback: the GPUs span nodes or their node is unknown, and the lowest
	// node with CPUs was chosen.
	Local bool
	// Reason explains the choice in one line.
	Reason string
}

// Prefix returns the numactl command prefix that binds the server's CPUs and
// memory to p.Node, or nil when there is nothing to bind. The host runs it;
// llama-server then takes --numa numactl (see Args). The flag spellings
// follow the numactl and llama.cpp documentation and are not checked against
// a pinned build.
func (p NUMAPlan) Prefix() []string {
	if p.Node < 0 {
		return nil
	}
	n := strconv.Itoa(p.Node)
	return []string{"numactl", "--cpunodebind=" + n, "--membind=" + n}
}

// Args returns the llama-server flags that go with Prefix.
func (p NUMAPlan) Args() []string {
	if p.Node < 0 {
		return nil
	}
	return []string{"--numa", "numactl"}
}

// PlanNUMA chooses the NUMA node for a server that uses the bound GPUs (none
// for a CPU-only server). It is deterministic:
//   - fewer than two nodes with CPUs: no binding;
//   - all bound GPUs attached to one node that has CPUs: that node (Local);
//   - otherwise (GPUs on different nodes, a node unknown, or CPU-only): the
//     lowest-numbered node with CPUs, not Local.
//
// It never assumes peer access between GPUs; it only places host threads and
// memory.
func (t Topology) PlanNUMA(gpus []GPUBinding) (NUMAPlan, error) {
	attached := -2 // -2 none seen yet, -1 mixed or unknown
	for _, g := range gpus {
		i := slices.IndexFunc(t.PCI, func(d PCIDevice) bool { return d.Address == g.Address })
		if i < 0 || !t.PCI[i].IsGPU() {
			return NUMAPlan{}, fmt.Errorf("%w: %s (%s)", ErrUnknownGPU, g.Address, g.Device)
		}
		n := t.PCI[i].NUMANode
		switch {
		case attached == -2:
			attached = n
		case attached != n:
			attached = -1
		}
	}
	var withCPUs []NUMANode
	for _, n := range t.Nodes {
		if len(n.CPUs) > 0 {
			withCPUs = append(withCPUs, n)
		}
	}
	if len(withCPUs) < 2 {
		return NUMAPlan{Node: -1, Reason: "fewer than two NUMA nodes with CPUs: no binding"}, nil
	}
	if attached >= 0 {
		for _, n := range withCPUs {
			if n.ID == attached {
				return NUMAPlan{Node: n.ID, CPUs: slices.Clone(n.CPUs), Local: true, Reason: "all GPUs attached to node " + strconv.Itoa(n.ID)}, nil
			}
		}
	}
	reason := "no GPU: lowest node with CPUs"
	switch {
	case attached == -1:
		reason = "GPUs on different or unknown nodes: lowest node with CPUs (remote for some GPUs)"
	case attached >= 0:
		reason = "GPU node has no CPUs: lowest node with CPUs (remote)"
	}
	n := withCPUs[0]
	return NUMAPlan{Node: n.ID, CPUs: slices.Clone(n.CPUs), Reason: reason}, nil
}

// BudgetDevices returns one KindRAM device per NUMA node ("numa0", ...) whose
// known memory size exceeds ramWorkspace (a node that small could hold
// nothing and is left out) or, without such nodes, one "ram" device of
// MemTotal, each with ramWorkspace held back, followed by the host-declared
// VRAM devices unchanged. Each GPU stays its own device; VRAM is never read
// from sysfs and never pooled.
func (t Topology) BudgetDevices(ramWorkspace int64, vram ...Device) ([]Device, error) {
	if ramWorkspace < 0 {
		return nil, errors.New("hostplan: ramWorkspace must be >= 0")
	}
	var out []Device
	for _, n := range t.Nodes {
		if n.MemTotal > ramWorkspace {
			out = append(out, Device{ID: "numa" + strconv.Itoa(n.ID), Kind: KindRAM, Capacity: n.MemTotal, Workspace: ramWorkspace})
		}
	}
	if len(out) == 0 {
		if t.MemTotal <= ramWorkspace {
			return nil, errors.New("hostplan: host memory size unknown or not above the workspace")
		}
		out = append(out, Device{ID: "ram", Kind: KindRAM, Capacity: t.MemTotal, Workspace: ramWorkspace})
	}
	for _, d := range vram {
		if d.Kind != KindVRAM {
			return nil, fmt.Errorf("hostplan: device %s is not VRAM", d.ID)
		}
		out = append(out, d)
	}
	return out, nil
}
