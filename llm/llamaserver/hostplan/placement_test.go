package hostplan

import (
	"errors"
	"reflect"
	"strings"
	"testing"
)

// A synthetic declared model: 4 blocks of 100 bytes, one KV head of 32, so
// one block's f16 KV cache at Context 10 is 10 * (32*2 + 32*2) = 1280 bytes.
var spec = ModelSpec{Blocks: 4, BlockBytes: 100, KV: KVShape{Layers: 4, KVHeads: 1, HeadDimK: 32, HeadDimV: 32}}

func TestPlanArgs(t *testing.T) {
	moe := spec
	moe.MoE = &MoEModel{Blocks: 4, DenseLeading: 1, Experts: 8, TopK: 2, ExpertBlockBytes: 60}
	cases := []struct {
		name string
		m    ModelSpec
		p    OffloadPlan
		mode Mode
		want string
	}{
		{"cpu", spec, OffloadPlan{Context: 10}, ModeCPU,
			"--device none --n-gpu-layers 0 --ctx-size 10 --cache-type-k f16 --cache-type-v f16"},
		{"gpu", spec, OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 5, Context: 10, CacheK: CacheQ8_0, CacheV: CacheQ8_0, FlashAttention: true}, ModeGPU,
			"--device CUDA0 --n-gpu-layers 5 --main-gpu 0 --ctx-size 10 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on"},
		// All blocks but not the output layer: still hybrid.
		{"blocks only", spec, OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 4, Context: 10}, ModeHybrid,
			"--device CUDA0 --n-gpu-layers 4 --main-gpu 0 --ctx-size 10 --cache-type-k f16 --cache-type-v f16"},
		{"hybrid", spec, OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 2, SplitMode: SplitNone, Context: 10}, ModeHybrid,
			"--device CUDA0 --n-gpu-layers 2 --split-mode none --main-gpu 0 --ctx-size 10 --cache-type-k f16 --cache-type-v f16"},
		{"kv on host", spec, OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 4, NoKVOffload: true, Context: 10}, ModeHybrid,
			"--device CUDA0 --n-gpu-layers 4 --main-gpu 0 --no-kv-offload --ctx-size 10 --cache-type-k f16 --cache-type-v f16"},
		{"dual", spec, OffloadPlan{Devices: []string{"CUDA0", "CUDA1"}, GPULayers: 5, SplitMode: SplitLayer, TensorSplit: []float64{3, 1.5}, MainGPU: 1, Context: 10}, ModeGPU,
			"--device CUDA0,CUDA1 --n-gpu-layers 5 --split-mode layer --tensor-split 3,1.5 --main-gpu 1 --ctx-size 10 --cache-type-k f16 --cache-type-v f16"},
		{"moe", moe, OffloadPlan{Devices: []string{"Vulkan0"}, GPULayers: 4, Context: 10, Experts: &ExpertOffload{CPUBlocks: 2}}, ModeHybrid,
			"--device Vulkan0 --n-gpu-layers 4 --main-gpu 0 --ctx-size 10 --cache-type-k f16 --cache-type-v f16 --n-cpu-moe 2"},
	}
	for _, c := range cases {
		a, err := c.p.Args(c.m)
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if got := strings.Join(a, " "); got != c.want {
			t.Errorf("%s:\n got %s\nwant %s", c.name, got, c.want)
		}
		if m := c.p.Mode(c.m); m != c.mode {
			t.Errorf("%s: mode %s, want %s", c.name, m, c.mode)
		}
	}
}

func TestPlanValidateRejects(t *testing.T) {
	ok := OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 4, Context: 10}
	if err := ok.Validate(spec); err != nil {
		t.Fatal(err)
	}
	mod := func(f func(*OffloadPlan)) OffloadPlan {
		p := ok
		p.Devices = append([]string(nil), ok.Devices...)
		f(&p)
		return p
	}
	for name, p := range map[string]OffloadPlan{
		"bad device":  mod(func(p *OffloadPlan) { p.Devices = []string{"CUDA 0"} }),
		"none device": mod(func(p *OffloadPlan) { p.Devices = []string{"none"} }),
		"dup device": mod(func(p *OffloadPlan) {
			p.Devices = []string{"CUDA0", "CUDA0"}
			p.SplitMode = SplitLayer
			p.TensorSplit = []float64{1, 1}
		}),
		"too many layers":    mod(func(p *OffloadPlan) { p.GPULayers = 6 }),
		"quantized v no fa":  mod(func(p *OffloadPlan) { p.CacheV = CacheQ4_0 }),
		"negative layers":    mod(func(p *OffloadPlan) { p.GPULayers = -1 }),
		"layers no device":   mod(func(p *OffloadPlan) { p.Devices = nil }),
		"cpu with kv flag":   {Context: 10, NoKVOffload: true},
		"main gpu":           mod(func(p *OffloadPlan) { p.MainGPU = 1 }),
		"split one device":   mod(func(p *OffloadPlan) { p.SplitMode = SplitLayer }),
		"two devices split":  mod(func(p *OffloadPlan) { p.Devices = []string{"CUDA0", "CUDA1"}; p.TensorSplit = []float64{1, 1} }),
		"two devices tsplit": mod(func(p *OffloadPlan) { p.Devices = []string{"CUDA0", "CUDA1"}; p.SplitMode = SplitRow }),
		"tsplit len":         mod(func(p *OffloadPlan) { p.TensorSplit = []float64{1, 1} }),
		"tsplit negative":    mod(func(p *OffloadPlan) { p.TensorSplit = []float64{-1} }),
		"tsplit zero sum":    mod(func(p *OffloadPlan) { p.TensorSplit = []float64{0} }),
		"context":            mod(func(p *OffloadPlan) { p.Context = 0 }),
		"cache type":         mod(func(p *OffloadPlan) { p.CacheK = "q3_k" }),
		"experts dense":      mod(func(p *OffloadPlan) { p.Experts = &ExpertOffload{CPUBlocks: 1} }),
		"fallback":           mod(func(p *OffloadPlan) { p.Fallback = "gpu1" }),
	} {
		if err := p.Validate(spec); err == nil {
			t.Errorf("%s: want error", name)
		}
	}
	for name, m := range map[string]ModelSpec{
		"blocks":    {BlockBytes: 1, KV: spec.KV},
		"kv layers": {Blocks: 3, BlockBytes: 1, KV: spec.KV},
		"moe":       {Blocks: 4, BlockBytes: 100, KV: spec.KV, MoE: &MoEModel{Blocks: 4, Experts: 8, TopK: 2, ExpertBlockBytes: 101}},
	} {
		if err := ok.Validate(m); err == nil {
			t.Errorf("model %s: want error", name)
		}
	}
}

func TestPlanMemory(t *testing.T) {
	const kv = 1280
	moe := spec
	moe.MoE = &MoEModel{Blocks: 4, DenseLeading: 1, Experts: 8, TopK: 2, ExpertBlockBytes: 60}
	cases := []struct {
		name string
		m    ModelSpec
		p    OffloadPlan
		want []int64 // per device, host last
	}{
		{"cpu", spec, OffloadPlan{Context: 10}, []int64{4 * (100 + kv)}},
		{"hybrid", spec, OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 3, Context: 10}, []int64{3 * (100 + kv), 100 + kv}},
		{"kv on host", spec, OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 3, NoKVOffload: true, Context: 10}, []int64{300, 100 + 4*kv}},
		// The output layer (GPULayers = Blocks+1) is not part of the estimate.
		{"output layer", spec, OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 5, Context: 10}, []int64{4 * (100 + kv), 0}},
		// 3 blocks split 1:1 -> 1.5 each, the remainder to the lower index.
		{"dual", spec, OffloadPlan{Devices: []string{"CUDA0", "CUDA1"}, GPULayers: 3, SplitMode: SplitLayer, TensorSplit: []float64{1, 1}, Context: 10},
			[]int64{2 * (100 + kv), 100 + kv, 100 + kv}},
		{"dual 3:1", spec, OffloadPlan{Devices: []string{"CUDA0", "CUDA1"}, GPULayers: 4, SplitMode: SplitLayer, TensorSplit: []float64{3, 1}, Context: 10},
			[]int64{3 * (100 + kv), 100 + kv, 0}},
		// Blocks 1..3 on the GPU; experts of block 1 (block 0 is dense and
		// on the host anyway) stay on the host.
		{"moe", moe, OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 3, Context: 10, Experts: &ExpertOffload{CPUBlocks: 2}},
			[]int64{3*(100+kv) - 60, 100 + kv + 60}},
	}
	for _, c := range cases {
		reqs, err := c.p.Memory(c.m, "ram")
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		var got []int64
		for _, r := range reqs {
			got = append(got, r.Bytes)
		}
		if !reflect.DeepEqual(got, c.want) || reqs[len(reqs)-1].Device != "ram" {
			t.Errorf("%s: got %v %+v, want %v", c.name, got, reqs, c.want)
		}
	}
	row := OffloadPlan{Devices: []string{"CUDA0", "CUDA1"}, GPULayers: 4, SplitMode: SplitRow, TensorSplit: []float64{1, 1}, Context: 10}
	if _, err := row.Memory(spec, "ram"); err == nil {
		t.Error("row split must not be estimated")
	}
}

// A plan that does not fit its budget is rejected as a whole; it is not
// shrunk, re-typed or moved.
func TestPlanAgainstBudget(t *testing.T) {
	b, _ := NewBudget(
		Device{ID: "ram", Kind: KindRAM, Capacity: 10_000, Workspace: 1000},
		Device{ID: "CUDA0", Kind: KindVRAM, Capacity: 4000, Workspace: 500},
	)
	full := OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 4, Context: 10}
	reqs, _ := full.Memory(spec, "ram") // CUDA0 needs 5520
	if _, err := b.Reserve(reqs...); !errors.Is(err, ErrOverBudget) {
		t.Fatalf("err=%v", err)
	}
	hybrid := OffloadPlan{Devices: []string{"CUDA0"}, GPULayers: 2, Context: 10}
	reqs, _ = hybrid.Memory(spec, "ram") // CUDA0 2760, ram 2760
	r, err := b.Reserve(reqs...)
	if err != nil {
		t.Fatal(err)
	}
	r.Release()
}

func TestPlanResolve(t *testing.T) {
	p := OffloadPlan{Devices: []string{"CUDA0", "CUDA1"}, GPULayers: 4, SplitMode: SplitLayer, TensorSplit: []float64{1, 1}, Context: 10, CacheK: CacheQ8_0, CacheV: CacheQ4_0, FlashAttention: true}
	got, fell, err := p.Resolve([]string{"CUDA1", "CUDA0", "CUDA2"})
	if err != nil || fell || !reflect.DeepEqual(got, p) {
		t.Fatalf("all present: %+v %v %v", got, fell, err)
	}
	if _, _, err := p.Resolve([]string{"CUDA0"}); !errors.Is(err, ErrDeviceUnavailable) || !strings.Contains(err.Error(), "CUDA1") {
		t.Fatalf("no fallback err=%v", err)
	}
	p.Fallback = FallbackCPU
	got, fell, err = p.Resolve(nil)
	if err != nil || !fell {
		t.Fatalf("fallback: %v %v", fell, err)
	}
	want := OffloadPlan{Context: 10, CacheK: CacheQ8_0, CacheV: CacheQ4_0, FlashAttention: true, Fallback: FallbackCPU}
	if !reflect.DeepEqual(got, want) || got.Mode(spec) != ModeCPU {
		t.Fatalf("fallback plan %+v", got)
	}
	if err := got.Validate(spec); err != nil {
		t.Fatalf("fallback plan invalid: %v", err)
	}
	// A CPU plan needs no device.
	if _, fell, err := (OffloadPlan{Context: 1}).Resolve(nil); err != nil || fell {
		t.Fatal(err)
	}
}
