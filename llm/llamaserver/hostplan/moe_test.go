package hostplan

import (
	"errors"
	"math"
	"reflect"
	"slices"
	"testing"
)

// All traces here are synthetic or hand-written. Hit rates computed from them
// test the simulator, not any model.

func mustTrace(t *testing.T, c SyntheticTraceConfig) ExpertTrace {
	t.Helper()
	tr, err := SyntheticTrace(c)
	if err != nil {
		t.Fatal(err)
	}
	return tr
}

func cloneTrace(t ExpertTrace) ExpertTrace {
	out := t
	out.Steps = make([]RouterStep, len(t.Steps))
	for i, s := range t.Steps {
		s.Experts = slices.Clone(s.Experts)
		s.Weights = slices.Clone(s.Weights)
		out.Steps[i] = s
	}
	return out
}

func TestSyntheticTraceDeterministic(t *testing.T) {
	c := SyntheticTraceConfig{Layers: 4, Experts: 16, TopK: 2, Tokens: 50, Skew: 1.3, Seed: 7}
	a, b := mustTrace(t, c), mustTrace(t, c)
	if !reflect.DeepEqual(a, b) {
		t.Fatal("same config, different trace")
	}
	if len(a.Steps) != 200 || a.Validate() != nil {
		t.Fatalf("steps=%d err=%v", len(a.Steps), a.Validate())
	}
	for _, s := range a.Steps {
		var sum float64
		for _, w := range s.Weights {
			if w <= 0 {
				t.Fatalf("non-positive weight %v", w)
			}
			sum += float64(w)
		}
		if math.Abs(sum-1) > 1e-5 {
			t.Fatalf("weights sum %v", sum)
		}
	}
	c.Seed = 8
	if reflect.DeepEqual(a, mustTrace(t, c)) {
		t.Fatal("seed ignored")
	}
	// TopK == Experts terminates (every expert selected each step).
	full := mustTrace(t, SyntheticTraceConfig{Layers: 1, Experts: 4, TopK: 4, Tokens: 3, Skew: 3})
	if full.Validate() != nil {
		t.Fatal(full.Validate())
	}
	for _, bad := range []SyntheticTraceConfig{
		{Layers: 1, Experts: 4, TopK: 5, Tokens: 1},
		{Layers: 1, Experts: 4, TopK: 1, Tokens: -1},
		{Layers: 1, Experts: 4, TopK: 1, Tokens: 1, Skew: 0.5},
		{Layers: 1, Experts: 4, TopK: 1, Tokens: 1, Skew: math.Inf(1)},
		{Layers: 1 << 13, Experts: 4, TopK: 1, Tokens: 1 << 13},
	} {
		if _, err := SyntheticTrace(bad); err == nil {
			t.Errorf("%+v: want error", bad)
		}
	}
}

func TestTraceValidate(t *testing.T) {
	ok := ExpertTrace{Layers: 2, Experts: 4, TopK: 2, Steps: []RouterStep{{Layer: 1, Experts: []int{0, 3}, Weights: []float32{0.5, 0.5}}}}
	if err := ok.Validate(); err != nil {
		t.Fatal(err)
	}
	for name, s := range map[string]RouterStep{
		"layer":     {Layer: 2, Experts: []int{0, 1}},
		"count":     {Experts: []int{0}},
		"range":     {Experts: []int{0, 4}},
		"duplicate": {Experts: []int{1, 1}},
		"weights":   {Experts: []int{0, 1}, Weights: []float32{1}},
		"negative":  {Experts: []int{0, 1}, Weights: []float32{1, -1}},
		"nan":       {Experts: []int{0, 1}, Weights: []float32{1, float32(math.NaN())}},
	} {
		tr := ok
		tr.Steps = []RouterStep{s}
		if tr.Validate() == nil {
			t.Errorf("%s: want error", name)
		}
	}
}

// A hand-written trace with known answers for each policy (capacity 2,
// TopK 1, one layer): accesses A B A C A B.
func TestSimulatePolicies(t *testing.T) {
	seq := []int{0, 1, 0, 2, 0, 1}
	tr := ExpertTrace{Layers: 1, Experts: 3, TopK: 1}
	for i, e := range seq {
		tr.Steps = append(tr.Steps, RouterStep{Token: i, Experts: []int{e}})
	}
	cases := []struct {
		cfg              SimConfig
		hits, evictions  int64
		wantMaxResidency int
	}{
		// LRU: A B (A hit) C evicts B, (A hit), B evicts C -> hits 2, ev 2
		{SimConfig{Policy: PolicyLRU, Capacity: 2}, 2, 2, 2},
		// LFU: counts A3 B2 C1; C evicts B (A has 2), B evicts C -> hits 2, ev 2
		{SimConfig{Policy: PolicyLFU, Capacity: 2}, 2, 2, 2},
		// Static hindsight {A, B}: every access but C hits = 5
		{SimConfig{Policy: PolicyStatic, Capacity: 2}, 5, 0, 2},
		// Static declared {C}: one hit
		{SimConfig{Policy: PolicyStatic, Capacity: 2, Static: []ExpertKey{{0, 2}}}, 1, 0, 1},
	}
	for _, c := range cases {
		c.cfg.ExpertBytes = 10
		r, err := Simulate(tr, c.cfg)
		if err != nil {
			t.Fatal(err)
		}
		if r.Accesses != 6 || r.Hits != c.hits || r.Misses != 6-c.hits || r.Evictions != c.evictions || r.MaxResident != c.wantMaxResidency {
			t.Errorf("%s %v: %+v", c.cfg.Policy, c.cfg.Static, r)
		}
		if r.LoadedBytes != r.Misses*10 || r.HitRate() != float64(c.hits)/6 {
			t.Errorf("%s: derived %+v", c.cfg.Policy, r)
		}
	}
}

// LFU keeps a frequent expert that a burst of one-off experts pushes out of
// LRU: A A A B C A with capacity 2 (LRU 2 hits, LFU 3).
func TestSimulateLFUKeepsFrequent(t *testing.T) {
	seq := []int{0, 0, 0, 1, 2, 0}
	tr := ExpertTrace{Layers: 1, Experts: 3, TopK: 1}
	for _, e := range seq {
		tr.Steps = append(tr.Steps, RouterStep{Experts: []int{e}})
	}
	lru, _ := Simulate(tr, SimConfig{Policy: PolicyLRU, Capacity: 2})
	lfu, _ := Simulate(tr, SimConfig{Policy: PolicyLFU, Capacity: 2})
	if lru.Hits != 2 || lfu.Hits != 3 {
		t.Fatalf("lfu %+v lru %+v", lfu, lru)
	}
}

// The simulator never changes routing: the trace is untouched, every
// selected expert is counted once, and the cache stays bounded.
func TestSimulateBoundedAndRoutingUnchanged(t *testing.T) {
	tr := mustTrace(t, SyntheticTraceConfig{Layers: 6, Experts: 32, TopK: 4, Tokens: 300, Skew: 1.2, Seed: 1})
	orig := cloneTrace(tr)
	for _, p := range []CachePolicy{PolicyLRU, PolicyLFU, PolicyStatic} {
		for _, capacity := range []int{4, 17, 64, 6 * 32} {
			r, err := Simulate(tr, SimConfig{Policy: p, Capacity: capacity})
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(tr, orig) {
				t.Fatalf("%s: trace modified", p)
			}
			if r.Accesses != int64(len(tr.Steps)*tr.TopK) || r.Hits+r.Misses != r.Accesses {
				t.Fatalf("%s cap %d: accesses %+v", p, capacity, r)
			}
			if r.MaxResident > capacity {
				t.Fatalf("%s cap %d: resident %d", p, capacity, r.MaxResident)
			}
			if capacity == 6*32 && p != PolicyStatic && r.Evictions != 0 {
				t.Fatalf("%s: evicted with room for every expert", p)
			}
		}
	}
	// Deterministic: the same input gives the same result.
	a, _ := Simulate(tr, SimConfig{Policy: PolicyLFU, Capacity: 17})
	b, _ := Simulate(tr, SimConfig{Policy: PolicyLFU, Capacity: 17})
	if a != b {
		t.Fatal("LFU not deterministic")
	}
	// With room for everything, only compulsory misses remain.
	full, _ := Simulate(tr, SimConfig{Policy: PolicyLRU, Capacity: 6 * 32})
	distinct := map[ExpertKey]bool{}
	for _, s := range tr.Steps {
		for _, e := range s.Experts {
			distinct[ExpertKey{s.Layer, e}] = true
		}
	}
	if full.Misses != int64(len(distinct)) {
		t.Fatalf("misses %d, distinct %d", full.Misses, len(distinct))
	}
}

func TestSimulateRejects(t *testing.T) {
	tr := mustTrace(t, SyntheticTraceConfig{Layers: 2, Experts: 8, TopK: 2, Tokens: 3})
	for name, c := range map[string]SimConfig{
		"capacity < topk": {Policy: PolicyLRU, Capacity: 1},
		"policy":          {Policy: "fifo", Capacity: 4},
		"bytes":           {Policy: PolicyLRU, Capacity: 4, ExpertBytes: -1},
		"static too big":  {Policy: PolicyStatic, Capacity: 2, Static: []ExpertKey{{0, 0}, {0, 1}, {0, 2}}},
		"static range":    {Policy: PolicyStatic, Capacity: 2, Static: []ExpertKey{{2, 0}}},
		"static dup":      {Policy: PolicyStatic, Capacity: 2, Static: []ExpertKey{{0, 1}, {0, 1}}},
	} {
		if _, err := Simulate(tr, c); err == nil {
			t.Errorf("%s: want error", name)
		}
	}
	if _, err := Simulate(ExpertTrace{}, SimConfig{Policy: PolicyLRU, Capacity: 1}); err == nil {
		t.Error("invalid trace")
	}
	r, _ := Simulate(ExpertTrace{Layers: 1, Experts: 1, TopK: 1}, SimConfig{Policy: PolicyLRU, Capacity: 1, ExpertBytes: math.MaxInt64})
	if r.HitRate() != 0 || r.LoadedBytes != 0 {
		t.Fatalf("empty trace %+v", r)
	}
}

func TestHottestExperts(t *testing.T) {
	tr := ExpertTrace{Layers: 2, Experts: 3, TopK: 1, Steps: []RouterStep{
		{Layer: 1, Experts: []int{2}}, {Layer: 0, Experts: []int{1}}, {Layer: 1, Experts: []int{2}}, {Layer: 0, Experts: []int{0}},
	}}
	got := HottestExperts(tr, 2)
	if want := []ExpertKey{{1, 2}, {0, 0}}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v want %v", got, want)
	}
	if len(HottestExperts(tr, 10)) != 3 || len(HottestExperts(tr, -1)) != 0 {
		t.Fatal("bounds")
	}
}

func TestPlanExpertOffload(t *testing.T) {
	// Synthetic declared layout: 10 blocks, 1 dense, 100 bytes of experts per
	// MoE block (900 in total).
	m := MoEModel{Blocks: 10, DenseLeading: 1, Experts: 8, TopK: 2, ExpertBlockBytes: 100}
	for _, c := range []struct {
		free int64
		cpu  int
		args []string
	}{
		{900, 0, nil},
		{10_000, 0, nil},
		{899, 2, []string{"--n-cpu-moe", "2"}}, // dense block 0 + block 1
		{500, 5, []string{"--n-cpu-moe", "5"}},
		{0, 10, []string{"--n-cpu-moe", "10"}},
		{-5, 10, []string{"--n-cpu-moe", "10"}},
	} {
		o, err := PlanExpertOffload(m, c.free)
		if err != nil || o.CPUBlocks != c.cpu || !reflect.DeepEqual(o.Args(), c.args) {
			t.Errorf("free %d: %+v %v %v", c.free, o, o.Args(), err)
			continue
		}
		host, gpu, err := o.Memory(m)
		if err != nil || host+gpu != 900 || (c.free >= 0 && gpu > c.free) {
			t.Errorf("free %d: host %d gpu %d %v", c.free, host, gpu, err)
		}
	}
	// Unsupported (dense) models fall back: no MoE flags.
	if _, err := PlanExpertOffload(MoEModel{Blocks: 10}, 0); !errors.Is(err, ErrNotMoE) {
		t.Fatalf("dense err=%v", err)
	}
	for _, bad := range []MoEModel{
		{Blocks: 10, Experts: 2, TopK: 3, ExpertBlockBytes: 1},
		{Blocks: 10, DenseLeading: 10, Experts: 8, TopK: 2, ExpertBlockBytes: 1},
		{Blocks: 10, Experts: 8, TopK: 2},
	} {
		if _, err := PlanExpertOffload(bad, 0); err == nil || errors.Is(err, ErrNotMoE) {
			t.Errorf("%+v: err=%v", bad, err)
		}
	}
	if _, _, err := (ExpertOffload{CPUBlocks: 11}).Memory(m); err == nil {
		t.Error("out of range")
	}
}

func TestExpertOverrideArgs(t *testing.T) {
	got, err := ExpertOverrideArgs([]int{7, 3, 3, 12}, "CPU")
	want := []string{"--override-tensor", `blk\.(3|7|12)\.ffn_(up|down|gate)_exps=CPU`}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q %v", got, err)
	}
	if got, err := ExpertOverrideArgs(nil, "CUDA0"); got != nil || err != nil {
		t.Fatalf("empty: %q %v", got, err)
	}
	for _, bad := range []struct {
		blocks []int
		buf    string
	}{{[]int{1}, ""}, {[]int{1}, "CPU=x"}, {[]int{1}, "a b"}, {[]int{-1}, "CPU"}} {
		if _, err := ExpertOverrideArgs(bad.blocks, bad.buf); err == nil {
			t.Errorf("%+v: want error", bad)
		}
	}
}
