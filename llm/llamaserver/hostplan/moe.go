package hostplan

import (
	"container/list"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
)

// Mixture-of-experts expert cache simulation (NCE-008).
//
// Simulate replays a router trace (which experts each token selected at each
// MoE layer) against a bounded expert cache and counts hits and misses. It
// only decides residency: every selected expert is used exactly as the router
// chose it; a miss means the expert would have to be loaded, never that
// another expert is used instead. Results on synthetic traces say nothing
// about a real model.

// RouterStep is the router's choice for one token at one MoE layer.
type RouterStep struct {
	Token int
	Layer int
	// Experts are the selected expert indices, in router order.
	Experts []int
	// Weights are the router weights of Experts. Optional; carried as given
	// and never used or changed by the simulator.
	Weights []float32
}

// ExpertTrace is a router trace.
type ExpertTrace struct {
	// Layers is the number of MoE layers, numbered 0..Layers-1 in the trace.
	Layers int
	// Experts is the number of experts per layer.
	Experts int
	// TopK is the number of experts selected per token and layer.
	TopK  int
	Steps []RouterStep
}

// Validate checks the trace's shape: every step selects TopK distinct
// in-range experts of an in-range layer, with either no weights or TopK
// finite, non-negative ones.
func (t ExpertTrace) Validate() error {
	if t.Layers <= 0 || t.Experts <= 0 || t.TopK <= 0 || t.TopK > t.Experts {
		return fmt.Errorf("hostplan: trace needs Layers > 0 and 0 < TopK <= Experts, got layers=%d experts=%d topk=%d", t.Layers, t.Experts, t.TopK)
	}
	seen := make([]int, t.Experts) // index+1 of the last step that selected it
	for i, s := range t.Steps {
		if s.Layer < 0 || s.Layer >= t.Layers {
			return fmt.Errorf("hostplan: step %d: layer %d out of range", i, s.Layer)
		}
		if len(s.Experts) != t.TopK {
			return fmt.Errorf("hostplan: step %d: %d experts selected, want %d", i, len(s.Experts), t.TopK)
		}
		if len(s.Weights) != 0 && len(s.Weights) != t.TopK {
			return fmt.Errorf("hostplan: step %d: %d weights for %d experts", i, len(s.Weights), t.TopK)
		}
		for _, e := range s.Experts {
			if e < 0 || e >= t.Experts {
				return fmt.Errorf("hostplan: step %d: expert %d out of range", i, e)
			}
			if seen[e] == i+1 {
				return fmt.Errorf("hostplan: step %d: expert %d selected twice", i, e)
			}
			seen[e] = i + 1
		}
		for _, w := range s.Weights {
			if !(w >= 0) || math.IsInf(float64(w), 0) {
				return fmt.Errorf("hostplan: step %d: invalid weight %v", i, w)
			}
		}
	}
	return nil
}

// SyntheticTraceConfig configures SyntheticTrace.
type SyntheticTraceConfig struct {
	Layers, Experts, TopK, Tokens int
	// Skew is the Zipf exponent of expert popularity within a layer: 0 means
	// uniform, otherwise it must be > 1. Each layer gets its own popularity
	// order.
	Skew float64
	// Seed makes the trace reproducible: the same config gives the same
	// trace on every platform.
	Seed uint64
}

// maxSyntheticSteps bounds SyntheticTrace (Tokens * Layers).
const maxSyntheticSteps = 1 << 24

// SyntheticTrace generates a deterministic router trace: Tokens tokens, each
// visiting every layer in order. Weights are positive and sum to 1 per step.
// It is a test input, not a model of any real router.
func SyntheticTrace(c SyntheticTraceConfig) (ExpertTrace, error) {
	t := ExpertTrace{Layers: c.Layers, Experts: c.Experts, TopK: c.TopK}
	if err := t.Validate(); err != nil {
		return ExpertTrace{}, err
	}
	if c.Tokens < 0 || (c.Skew != 0 && !(c.Skew > 1)) || math.IsInf(c.Skew, 0) {
		return ExpertTrace{}, errors.New("hostplan: synthetic trace needs Tokens >= 0 and Skew 0 or a finite value > 1")
	}
	if c.Tokens > 0 && c.Layers > maxSyntheticSteps/c.Tokens {
		return ExpertTrace{}, fmt.Errorf("hostplan: synthetic trace exceeds %d steps", maxSyntheticSteps)
	}
	r := rand.New(rand.NewPCG(c.Seed, c.Seed^0x9e3779b97f4a7c15))
	perm := make([][]int, c.Layers)
	for l := range perm {
		perm[l] = r.Perm(c.Experts)
	}
	draw := func() int { return r.IntN(c.Experts) }
	if c.Skew > 1 {
		z := rand.NewZipf(r, c.Skew, 1, uint64(c.Experts-1))
		draw = func() int { return int(z.Uint64()) }
	}
	t.Steps = make([]RouterStep, 0, c.Tokens*c.Layers)
	used := make([]bool, c.Experts)
	raw := make([]float64, c.TopK)
	for tok := 0; tok < c.Tokens; tok++ {
		for l := 0; l < c.Layers; l++ {
			clear(used)
			step := RouterStep{Token: tok, Layer: l, Experts: make([]int, 0, c.TopK), Weights: make([]float32, c.TopK)}
			for tries := 0; len(step.Experts) < c.TopK && tries < 64*c.TopK; tries++ {
				if k := draw(); !used[k] {
					used[k] = true
					step.Experts = append(step.Experts, perm[l][k])
				}
			}
			for k := 0; len(step.Experts) < c.TopK; k++ { // bounded fill, still distinct
				if !used[k] {
					used[k] = true
					step.Experts = append(step.Experts, perm[l][k])
				}
			}
			var sum float64
			for i := range raw {
				raw[i] = 0.05 + r.Float64()
				sum += raw[i]
			}
			for i := range raw {
				step.Weights[i] = float32(raw[i] / sum)
			}
			t.Steps = append(t.Steps, step)
		}
	}
	return t, nil
}

// CachePolicy selects the simulated expert cache policy.
type CachePolicy string

const (
	// PolicyLRU evicts the least recently used expert.
	PolicyLRU CachePolicy = "lru"
	// PolicyLFU evicts the expert used least often so far (counts persist
	// across evictions); ties go to the least recently used, then the lowest
	// layer and expert.
	PolicyLFU CachePolicy = "lfu"
	// PolicyStatic keeps a fixed resident set and never evicts: the static
	// placement baseline. A miss streams the expert without caching it.
	PolicyStatic CachePolicy = "static"
)

// ExpertKey names one expert of one layer.
type ExpertKey struct{ Layer, Expert int }

func (a ExpertKey) compare(b ExpertKey) int {
	if a.Layer != b.Layer {
		return a.Layer - b.Layer
	}
	return a.Expert - b.Expert
}

// SimConfig configures Simulate.
type SimConfig struct {
	Policy CachePolicy
	// Capacity is the number of experts (over all layers) the cache holds.
	// It must be >= the trace's TopK so the experts of one step always fit.
	Capacity int
	// ExpertBytes is the declared size of one expert's weights. When > 0,
	// SimResult.LoadedBytes is Misses * ExpertBytes.
	ExpertBytes int64
	// Static is the resident set for PolicyStatic: at most Capacity distinct,
	// in-range keys. Nil selects the Capacity experts used most often in the
	// trace itself (ties by layer, then expert), a hindsight baseline.
	Static []ExpertKey
}

// SimResult reports one simulation of one trace.
type SimResult struct {
	Policy   CachePolicy
	Capacity int
	// Accesses is the number of expert uses: TopK per step, always.
	Accesses, Hits, Misses, Evictions int64
	// MaxResident is the most experts cached at any time (<= Capacity).
	MaxResident int
	// LoadedBytes is Misses * SimConfig.ExpertBytes, saturating: a derived
	// number, not a measured transfer.
	LoadedBytes int64
}

// HitRate is Hits / Accesses, 0 for an empty trace.
func (r SimResult) HitRate() float64 {
	if r.Accesses == 0 {
		return 0
	}
	return float64(r.Hits) / float64(r.Accesses)
}

// Simulate replays t against a bounded expert cache. It does not modify t and
// never changes which experts a step uses.
func Simulate(t ExpertTrace, c SimConfig) (SimResult, error) {
	if err := t.Validate(); err != nil {
		return SimResult{}, err
	}
	if c.Capacity < t.TopK {
		return SimResult{}, fmt.Errorf("hostplan: cache capacity %d is below TopK %d", c.Capacity, t.TopK)
	}
	if c.ExpertBytes < 0 {
		return SimResult{}, errors.New("hostplan: ExpertBytes must be >= 0")
	}
	res := SimResult{Policy: c.Policy, Capacity: c.Capacity}
	switch c.Policy {
	case PolicyLRU:
		simLRU(t, c.Capacity, &res)
	case PolicyLFU:
		simLFU(t, c.Capacity, &res)
	case PolicyStatic:
		if err := simStatic(t, c, &res); err != nil {
			return SimResult{}, err
		}
	default:
		return SimResult{}, fmt.Errorf("hostplan: unknown cache policy %q", c.Policy)
	}
	if c.ExpertBytes > 0 {
		res.LoadedBytes = math.MaxInt64
		if res.Misses <= math.MaxInt64/c.ExpertBytes {
			res.LoadedBytes = res.Misses * c.ExpertBytes
		}
	}
	return res, nil
}

// In simLRU and simLFU a miss always finds a victim the current step does not
// use: when a new expert is inserted at most TopK-1 resident experts belong to
// the current step, and Capacity >= TopK.

func simLRU(t ExpertTrace, capacity int, res *SimResult) {
	order := list.New() // front = most recently used
	at := map[ExpertKey]*list.Element{}
	for _, s := range t.Steps {
		for _, e := range s.Experts {
			k := ExpertKey{s.Layer, e}
			res.Accesses++
			if el, ok := at[k]; ok {
				res.Hits++
				order.MoveToFront(el)
				continue
			}
			res.Misses++
			if order.Len() == capacity {
				victim := order.Back()
				delete(at, victim.Value.(ExpertKey))
				order.Remove(victim)
				res.Evictions++
			}
			at[k] = order.PushFront(k)
			res.MaxResident = max(res.MaxResident, order.Len())
		}
	}
}

func simLFU(t ExpertTrace, capacity int, res *SimResult) {
	type use struct {
		count int64
		last  int // index of the last step that used it
	}
	uses := map[ExpertKey]*use{}
	resident := map[ExpertKey]bool{}
	for i, s := range t.Steps {
		for _, e := range s.Experts {
			k := ExpertKey{s.Layer, e}
			res.Accesses++
			u := uses[k]
			if u == nil {
				u = &use{}
				uses[k] = u
			}
			u.count++
			u.last = i
			if resident[k] {
				res.Hits++
				continue
			}
			res.Misses++
			if len(resident) == capacity {
				var victim ExpertKey
				var vu *use
				for rk := range resident {
					ru := uses[rk]
					if ru.last == i {
						continue // in use by this step
					}
					if vu == nil || ru.count < vu.count ||
						(ru.count == vu.count && (ru.last < vu.last || (ru.last == vu.last && rk.compare(victim) < 0))) {
						victim, vu = rk, ru
					}
				}
				delete(resident, victim)
				res.Evictions++
			}
			resident[k] = true
			res.MaxResident = max(res.MaxResident, len(resident))
		}
	}
}

func simStatic(t ExpertTrace, c SimConfig, res *SimResult) error {
	set := c.Static
	if set == nil {
		set = HottestExperts(t, c.Capacity)
	}
	if len(set) > c.Capacity {
		return fmt.Errorf("hostplan: static set has %d experts, capacity is %d", len(set), c.Capacity)
	}
	resident := make(map[ExpertKey]bool, len(set))
	for _, k := range set {
		if k.Layer < 0 || k.Layer >= t.Layers || k.Expert < 0 || k.Expert >= t.Experts {
			return fmt.Errorf("hostplan: static expert %+v out of range", k)
		}
		if resident[k] {
			return fmt.Errorf("hostplan: static expert %+v listed twice", k)
		}
		resident[k] = true
	}
	res.MaxResident = len(resident)
	for _, s := range t.Steps {
		for _, e := range s.Experts {
			res.Accesses++
			if resident[ExpertKey{s.Layer, e}] {
				res.Hits++
			} else {
				res.Misses++
			}
		}
	}
	return nil
}

// HottestExperts returns the n experts t uses most often, most used first
// (ties by layer, then expert). It is the hindsight placement PolicyStatic
// uses when SimConfig.Static is nil.
func HottestExperts(t ExpertTrace, n int) []ExpertKey {
	counts := map[ExpertKey]int64{}
	for _, s := range t.Steps {
		for _, e := range s.Experts {
			counts[ExpertKey{s.Layer, e}]++
		}
	}
	keys := make([]ExpertKey, 0, len(counts))
	for k := range counts {
		keys = append(keys, k)
	}
	slices.SortFunc(keys, func(a, b ExpertKey) int {
		if counts[a] != counts[b] {
			if counts[a] > counts[b] {
				return -1
			}
			return 1
		}
		return a.compare(b)
	})
	return keys[:max(0, min(n, len(keys)))]
}
