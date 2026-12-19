package hostplan

import (
	"errors"
	"os"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"testing/fstest"
)

// Topology fixtures are in-memory sysfs/procfs trees (fstest.MapFS): PCI
// addresses contain ':', which Go module zips do not allow in file names, so
// they cannot live under testdata. The values are synthetic, shaped like real
// sysfs files.

func addPCI(m fstest.MapFS, addr, class, vendor, device, numa, local string) {
	dir := "sys/bus/pci/devices/" + addr + "/"
	files := map[string]string{
		"class": class, "vendor": vendor, "device": device, "numa_node": numa, "local_cpulist": local,
		"current_link_speed": "2.5 GT/s PCIe", "max_link_speed": "8.0 GT/s PCIe",
		"current_link_width": "16", "max_link_width": "16",
	}
	for f, v := range files {
		m[dir+f] = &fstest.MapFile{Data: []byte(v + "\n")}
	}
}

func addNode(m fstest.MapFS, id int, cpus string, memKB int64) {
	dir := "sys/devices/system/node/node" + strconv.Itoa(id) + "/"
	m[dir+"cpulist"] = &fstest.MapFile{Data: []byte(cpus + "\n")}
	m[dir+"meminfo"] = &fstest.MapFile{Data: []byte("Node " + strconv.Itoa(id) + " MemTotal:       " + strconv.FormatInt(memKB, 10) + " kB\nNode " + strconv.Itoa(id) + " MemFree:  1 kB\n")}
}

// dualSocket: two nodes, one GPU on each, a NIC on node 0, a memory-only
// node 2 and non-node entries sysfs also has.
func dualSocket() fstest.MapFS {
	m := fstest.MapFS{
		"proc/meminfo":                        {Data: []byte("MemTotal:       263000000 kB\nMemFree: 1 kB\n")},
		"sys/devices/system/node/online":      {Data: []byte("0-2\n")},
		"sys/devices/system/node/has_cpu":     {Data: []byte("0-1\n")},
		"sys/devices/system/node/power/x":     {Data: []byte("")},
		"sys/devices/system/node/nodeX/x":     {Data: []byte("")},
		"sys/bus/pci/devices/0000:00:00.0/rf": {Data: []byte("")}, // no class file: skipped
	}
	addNode(m, 1, "8-15,24-31", 131072000)
	addNode(m, 0, "0-7,16-23", 131072000)
	addNode(m, 2, "", 1048576)
	addPCI(m, "0000:af:00.0", "0x030200", "0x10de", "0x1b80", "1", "8-15,24-31")
	addPCI(m, "0000:3b:00.0", "0x030000", "0x10de", "0x1cb2", "0", "0-7,16-23")
	addPCI(m, "0000:18:00.0", "0x020000", "0x8086", "0x1572", "0", "0-7,16-23")
	return m
}

// workstation: no NUMA directory entries beyond node0, GPU with unknown node.
func workstation() fstest.MapFS {
	m := fstest.MapFS{"proc/meminfo": {Data: []byte("MemTotal:       32768000 kB\n")}}
	addNode(m, 0, "0-11", 32768000)
	addPCI(m, "0000:05:00.0", "0x030000", "0x10de", "0x1cb2", "-1", "0-11")
	return m
}

func TestReadTopologyDualSocket(t *testing.T) {
	topo, err := ReadTopology(dualSocket())
	if err != nil {
		t.Fatal(err)
	}
	if topo.MemTotal != 263000000*1024 {
		t.Fatalf("MemTotal %d", topo.MemTotal)
	}
	wantNodes := []NUMANode{
		{ID: 0, CPUs: append(seq(0, 7), seq(16, 23)...), MemTotal: 131072000 * 1024},
		{ID: 1, CPUs: append(seq(8, 15), seq(24, 31)...), MemTotal: 131072000 * 1024},
		{ID: 2, MemTotal: 1048576 * 1024},
	}
	if !reflect.DeepEqual(topo.Nodes, wantNodes) {
		t.Fatalf("nodes %+v", topo.Nodes)
	}
	if len(topo.PCI) != 3 || topo.PCI[0].Address != "0000:18:00.0" || topo.PCI[2].Address != "0000:af:00.0" {
		t.Fatalf("pci %+v", topo.PCI)
	}
	gpus := topo.GPUs()
	if len(gpus) != 2 {
		t.Fatalf("gpus %+v", gpus)
	}
	want := PCIDevice{Address: "0000:3b:00.0", Class: 0x030000, Vendor: 0x10de, Device: 0x1cb2, NUMANode: 0,
		LocalCPUs: wantNodes[0].CPUs, LinkSpeed: "2.5 GT/s PCIe", MaxLinkSpeed: "8.0 GT/s PCIe", LinkWidth: 16, MaxLinkWidth: 16}
	if !reflect.DeepEqual(gpus[0], want) {
		t.Fatalf("gpu0 %+v", gpus[0])
	}
	if gpus[1].Class != 0x030200 || gpus[1].NUMANode != 1 || topo.PCI[0].IsGPU() {
		t.Fatalf("gpu1 %+v / nic %+v", gpus[1], topo.PCI[0])
	}
	// Deterministic: same tree, same result.
	again, _ := ReadTopology(dualSocket())
	if !reflect.DeepEqual(topo, again) {
		t.Fatal("not deterministic")
	}
}

func seq(a, b int) []int {
	var out []int
	for i := a; i <= b; i++ {
		out = append(out, i)
	}
	return out
}

func TestReadTopologyMissingAndMalformed(t *testing.T) {
	topo, err := ReadTopology(fstest.MapFS{})
	if err != nil || len(topo.Nodes) != 0 || len(topo.PCI) != 0 || topo.MemTotal != 0 {
		t.Fatalf("empty fs: %+v %v", topo, err)
	}
	m := workstation()
	m["proc/meminfo"] = &fstest.MapFile{Data: []byte("MemTotal: lots kB\n")}
	m["sys/devices/system/node/node0/cpulist"] = &fstest.MapFile{Data: []byte("3-1\n")}
	m["sys/bus/pci/devices/0000:05:00.0/numa_node"] = &fstest.MapFile{Data: []byte("x\n")}
	m["sys/bus/pci/devices/0000:05:00.0/vendor"] = &fstest.MapFile{Data: []byte("0x1ffff\n")}
	m["sys/bus/pci/devices/0000:05:00.0/max_link_width"] = &fstest.MapFile{Data: []byte("-4\n")}
	m["sys/bus/pci/devices/0000:05:00.0/local_cpulist"] = &fstest.MapFile{Data: []byte(strings.Repeat("1,", maxSysfsFile))}
	m["sys/bus/pci/devices/0000:06:00.0/class"] = &fstest.MapFile{Data: []byte("0xzz\n")}
	topo, err = ReadTopology(m)
	if err != nil {
		t.Fatal(err)
	}
	if topo.MemTotal != 0 || topo.Nodes[0].CPUs != nil || topo.Nodes[0].MemTotal == 0 {
		t.Fatalf("malformed host fields not unknown: %+v", topo)
	}
	if len(topo.PCI) != 1 {
		t.Fatalf("bad class not skipped: %+v", topo.PCI)
	}
	d := topo.PCI[0]
	if d.NUMANode != -1 || d.Vendor != 0 || d.MaxLinkWidth != 0 || d.LocalCPUs != nil || d.Device != 0x1cb2 {
		t.Fatalf("malformed device fields not unknown: %+v", d)
	}
}

func TestReadTopologyBounds(t *testing.T) {
	m := fstest.MapFS{}
	for i := 0; i <= maxPCI; i++ {
		m["sys/bus/pci/devices/d"+strconv.Itoa(i)+"/class"] = &fstest.MapFile{Data: []byte("0x030000")}
	}
	if _, err := ReadTopology(m); err == nil {
		t.Fatal("PCI bound not enforced")
	}
	m = fstest.MapFS{}
	for i := 0; i <= maxNodes; i++ {
		addNode(m, i, "0", 1)
	}
	if _, err := ReadTopology(m); err == nil {
		t.Fatal("node bound not enforced")
	}
}

func TestCPUList(t *testing.T) {
	for in, want := range map[string][]int{
		"":            nil,
		"0":           {0},
		"0-3,8,10-11": {0, 1, 2, 3, 8, 10, 11},
		"5,1-2,2":     {1, 2, 5},
	} {
		got, err := ParseCPUList(in)
		if err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("%q: %v %v", in, got, err)
		}
	}
	for _, bad := range []string{"a", "1-", "-1", "3-1", "1,,2", "0-65536", "0-9223372036854775807"} {
		if _, err := ParseCPUList(bad); err == nil {
			t.Errorf("%q: want error", bad)
		}
	}
	if got := FormatCPUList([]int{11, 0, 1, 2, 2, 8, 10}); got != "0-2,8,10-11" {
		t.Fatalf("format %q", got)
	}
	if FormatCPUList(nil) != "" {
		t.Fatal("empty")
	}
}

func TestPlanNUMA(t *testing.T) {
	dual, _ := ReadTopology(dualSocket())
	ws, _ := ReadTopology(workstation())
	g0 := GPUBinding{Device: "CUDA0", Address: "0000:3b:00.0"}
	g1 := GPUBinding{Device: "CUDA1", Address: "0000:af:00.0"}
	cases := []struct {
		name  string
		topo  Topology
		gpus  []GPUBinding
		node  int
		local bool
	}{
		{"gpu on node 1", dual, []GPUBinding{g1}, 1, true},
		{"gpu on node 0", dual, []GPUBinding{g0}, 0, true},
		{"gpus span nodes", dual, []GPUBinding{g1, g0}, 0, false},
		{"cpu only", dual, nil, 0, false},
		{"single node", ws, []GPUBinding{{Device: "CUDA0", Address: "0000:05:00.0"}}, -1, false},
	}
	for _, c := range cases {
		p, err := c.topo.PlanNUMA(c.gpus)
		if err != nil || p.Node != c.node || p.Local != c.local || p.Reason == "" {
			t.Errorf("%s: %+v %v", c.name, p, err)
		}
	}
	p, _ := dual.PlanNUMA([]GPUBinding{g1})
	if got := strings.Join(append(p.Prefix(), p.Args()...), " "); got != "numactl --cpunodebind=1 --membind=1 --numa numactl" {
		t.Fatalf("args %q", got)
	}
	if FormatCPUList(p.CPUs) != "8-15,24-31" {
		t.Fatalf("cpus %v", p.CPUs)
	}
	none, _ := ws.PlanNUMA(nil)
	if none.Prefix() != nil || none.Args() != nil {
		t.Fatal("binding without NUMA")
	}
	// A GPU whose node is unknown on a NUMA machine: deterministic fallback.
	m := dualSocket()
	m["sys/bus/pci/devices/0000:af:00.0/numa_node"] = &fstest.MapFile{Data: []byte("-1\n")}
	unk, _ := ReadTopology(m)
	if p, _ := unk.PlanNUMA([]GPUBinding{g1}); p.Node != 0 || p.Local {
		t.Fatalf("unknown node %+v", p)
	}
	// A GPU attached to a memory-only node.
	m = dualSocket()
	m["sys/bus/pci/devices/0000:af:00.0/numa_node"] = &fstest.MapFile{Data: []byte("2\n")}
	mo, _ := ReadTopology(m)
	if p, _ := mo.PlanNUMA([]GPUBinding{g1}); p.Node != 0 || p.Local {
		t.Fatalf("memory-only node %+v", p)
	}
	for _, bad := range []GPUBinding{{Device: "CUDA9", Address: "0000:99:00.0"}, {Device: "x", Address: "0000:18:00.0"}} {
		if _, err := dual.PlanNUMA([]GPUBinding{bad}); !errors.Is(err, ErrUnknownGPU) {
			t.Errorf("%+v: err=%v", bad, err)
		}
	}
}

// Per-device budgets: RAM per NUMA node from sysfs, VRAM only as declared
// by the host, one device per GPU.
func TestBudgetDevices(t *testing.T) {
	dual, _ := ReadTopology(dualSocket())
	vram := []Device{
		{ID: "CUDA0", Kind: KindVRAM, Capacity: 2 << 30, Workspace: 256 << 20},
		{ID: "CUDA1", Kind: KindVRAM, Capacity: 8 << 30, Workspace: 512 << 20},
	}
	devs, err := dual.BudgetDevices(1<<30, vram...)
	if err != nil {
		t.Fatal(err)
	}
	var ids []string
	for _, d := range devs {
		ids = append(ids, d.ID)
	}
	if strings.Join(ids, ",") != "numa0,numa1,CUDA0,CUDA1" || devs[0].Capacity != 131072000*1024 || devs[0].Workspace != 1<<30 {
		t.Fatalf("devices %+v", devs)
	}
	b, err := NewBudget(devs...)
	if err != nil {
		t.Fatal(err)
	}
	// No pooling: 3 GiB fits neither GPU alone even though the two sum to 10.
	if _, err := b.Reserve(Request{Device: "CUDA0", Bytes: 3 << 30}); !errors.Is(err, ErrOverBudget) {
		t.Fatalf("err=%v", err)
	}

	ws, _ := ReadTopology(fstest.MapFS{"proc/meminfo": {Data: []byte("MemTotal: 1024 kB\n")}})
	devs, err = ws.BudgetDevices(0)
	if err != nil || len(devs) != 1 || devs[0].ID != "ram" || devs[0].Capacity != 1<<20 {
		t.Fatalf("no NUMA: %+v %v", devs, err)
	}
	// The 1 GiB memory-only node is kept with a smaller workspace.
	if devs, _ := dual.BudgetDevices(1 << 20); len(devs) != 3 || devs[2].ID != "numa2" {
		t.Fatalf("small node: %+v", devs)
	}
	if _, err := dual.BudgetDevices(-1); err == nil {
		t.Fatal("negative workspace")
	}
	if _, err := (Topology{}).BudgetDevices(0); err == nil {
		t.Fatal("unknown memory")
	}
	if _, err := dual.BudgetDevices(0, Device{ID: "x", Kind: KindRAM, Capacity: 1}); err == nil {
		t.Fatal("non-VRAM declared device")
	}
}

func TestMeminfoOverflow(t *testing.T) {
	for v, want := range map[string]int64{
		"9007199254740991":    9007199254740991 * 1024,
		"9007199254740992":    0, // * 1024 overflows int64
		"9223372036854775807": 0,
		"-1":                  0,
		"x":                   0,
	} {
		topo, _ := ReadTopology(fstest.MapFS{"proc/meminfo": {Data: []byte("MemTotal: " + v + " kB\n")}})
		if topo.MemTotal != want {
			t.Errorf("%s: MemTotal %d, want %d", v, topo.MemTotal, want)
		}
	}
}

// Smoke test on the real host (Linux only). Nothing about the hardware is
// asserted, only that the real sysfs layout (PCI entries are symlinks) is
// read: every entry with a readable class file is reported.
func TestReadTopologyHost(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("sysfs is Linux-only")
	}
	topo, err := ReadTopology(os.DirFS("/"))
	if err != nil {
		t.Fatal(err)
	}
	entries, _ := os.ReadDir("/sys/bus/pci/devices")
	readable := 0
	for _, e := range entries {
		if _, err := os.ReadFile("/sys/bus/pci/devices/" + e.Name() + "/class"); err == nil {
			readable++
		}
	}
	if len(topo.PCI) != readable {
		t.Fatalf("read %d PCI devices, sysfs has %d with a class", len(topo.PCI), readable)
	}
	if len(topo.Nodes) > maxNodes || len(topo.PCI) > maxPCI {
		t.Fatalf("bounds: %d nodes %d pci", len(topo.Nodes), len(topo.PCI))
	}
}
