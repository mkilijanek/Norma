package hostplan

import (
	"errors"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// CPU/GPU/hybrid placement for llama-server (NCE-009).
//
// An OffloadPlan is the host's explicit, declared decision about where one
// llama-server runs a model: which devices, how many blocks are offloaded,
// how they are split, and where the KV cache lives. Validate checks it, Args
// renders it as llama-server flags, Memory estimates per-device bytes from
// declared sizes for a Budget, and Resolve picks the plan to run when devices
// are missing. Nothing here launches the server or probes a device, and the
// flag names follow the llama.cpp documentation without having been checked
// against a pinned build.

// SplitMode is llama-server's --split-mode.
type SplitMode string

const (
	// SplitNone runs on one device.
	SplitNone SplitMode = "none"
	// SplitLayer gives each device whole blocks.
	SplitLayer SplitMode = "layer"
	// SplitRow splits each block's tensors across devices.
	SplitRow SplitMode = "row"
)

// Fallback declares what happens when a planned device is unavailable.
type Fallback string

const (
	// FallbackNone fails (the zero value): nothing silently moves to the CPU.
	FallbackNone Fallback = ""
	// FallbackCPU runs the same model, context and cache types on the CPU
	// only. Only whole-plan fallback is declared here: which individual
	// operations the server's scheduler runs on the CPU is decided inside
	// llama.cpp and is not visible or controllable through llama-server.
	FallbackCPU Fallback = "cpu"
)

// ErrDeviceUnavailable reports that a plan's device is missing and the plan
// declares no fallback.
var ErrDeviceUnavailable = errors.New("hostplan: planned device unavailable")

// ModelSpec declares the parts of a model's layout a plan needs, as read by
// the host from its GGUF metadata.
type ModelSpec struct {
	// Blocks is the number of transformer blocks (block_count).
	Blocks int
	// BlockBytes is the declared size of one block's weights, experts
	// included. Weights outside the blocks (token embeddings, output head)
	// are not part of Memory's estimate; reserve them separately.
	BlockBytes int64
	// KV is the attention shape; KV.Layers must equal Blocks.
	KV KVShape
	// MoE, when non-nil, declares the expert layout (MoE.Blocks must equal
	// Blocks and MoE.ExpertBlockBytes must not exceed BlockBytes).
	MoE *MoEModel
}

// OffloadPlan is a CPU, GPU or hybrid placement for one llama-server.
type OffloadPlan struct {
	// Devices are llama-server device names (--device), e.g. "CUDA0". Empty
	// means CPU only (--device none).
	Devices []string
	// GPULayers is --n-gpu-layers: how many blocks (the last ones) are
	// offloaded, in [0, Blocks+1]. llama.cpp counts the output layer as one
	// more layer, so Blocks+1 offloads every block and the output layer.
	// It must be 0 with no devices.
	GPULayers int
	// SplitMode is required with more than one device and must be empty or
	// SplitNone with one.
	SplitMode SplitMode
	// TensorSplit gives each device's share (--tensor-split), one
	// non-negative value per device with a positive sum. It is required
	// with more than one device, because the server's own default depends on
	// the free memory it sees at start, which the host cannot plan for.
	TensorSplit []float64
	// MainGPU is the index into Devices of --main-gpu.
	MainGPU int
	// NoKVOffload keeps the whole KV cache in host memory (--no-kv-offload).
	NoKVOffload bool
	// Context is the total KV cells (--ctx-size), shared by all slots.
	Context int
	// CacheK and CacheV are --cache-type-k / --cache-type-v; empty means f16.
	// A plan never changes them, not even on fallback.
	CacheK, CacheV CacheType
	// FlashAttention adds --flash-attn on. llama.cpp needs flash attention
	// for a quantized V cache, so Validate requires it then. (Older builds
	// spell the flag as a bare -fa; check the pinned build.)
	FlashAttention bool
	// Experts, for an MoE model, keeps some blocks' experts in host memory.
	Experts *ExpertOffload
	// Fallback declares whether Resolve may fall back to the CPU.
	Fallback Fallback
}

// Mode names a plan's placement.
type Mode string

const (
	ModeCPU    Mode = "cpu"
	ModeGPU    Mode = "gpu"
	ModeHybrid Mode = "hybrid"
)

var deviceRE = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9_]*$`)

func cacheOrF16(t CacheType) CacheType {
	if t == "" {
		return CacheF16
	}
	return t
}

func (m ModelSpec) validate() error {
	if m.Blocks <= 0 || m.BlockBytes <= 0 {
		return errors.New("hostplan: model needs Blocks > 0 and declared BlockBytes > 0")
	}
	if m.KV.Layers != m.Blocks {
		return fmt.Errorf("hostplan: KV.Layers %d != Blocks %d", m.KV.Layers, m.Blocks)
	}
	if err := m.KV.validate(); err != nil {
		return err
	}
	if m.MoE != nil {
		if err := m.MoE.validate(); err != nil {
			return err
		}
		if m.MoE.Blocks != m.Blocks || m.MoE.ExpertBlockBytes > m.BlockBytes {
			return errors.New("hostplan: MoE layout does not match the model")
		}
	}
	return nil
}

// Validate checks p against m. It never adjusts anything.
func (p OffloadPlan) Validate(m ModelSpec) error {
	if err := m.validate(); err != nil {
		return err
	}
	seen := map[string]bool{}
	for _, d := range p.Devices {
		if !deviceRE.MatchString(d) || strings.EqualFold(d, "none") {
			return fmt.Errorf("hostplan: invalid device name %q", d)
		}
		if seen[d] {
			return fmt.Errorf("hostplan: device %s listed twice", d)
		}
		seen[d] = true
	}
	n := len(p.Devices)
	switch {
	case p.GPULayers < 0 || p.GPULayers > m.Blocks+1:
		return fmt.Errorf("hostplan: GPULayers %d not in [0, %d]", p.GPULayers, m.Blocks+1)
	case n == 0 && p.GPULayers != 0:
		return errors.New("hostplan: GPULayers > 0 needs a device")
	case n == 0 && (p.SplitMode != "" || p.TensorSplit != nil || p.MainGPU != 0 || p.NoKVOffload):
		return errors.New("hostplan: a CPU-only plan takes no split, main GPU or KV offload setting")
	case n > 0 && (p.MainGPU < 0 || p.MainGPU >= n):
		return fmt.Errorf("hostplan: MainGPU %d not in [0, %d)", p.MainGPU, n)
	case n == 1 && p.SplitMode != "" && p.SplitMode != SplitNone:
		return fmt.Errorf("hostplan: split mode %q needs more than one device", p.SplitMode)
	case n > 1 && p.SplitMode != SplitLayer && p.SplitMode != SplitRow:
		return errors.New("hostplan: more than one device needs SplitMode layer or row")
	case n > 1 && len(p.TensorSplit) != n:
		return fmt.Errorf("hostplan: TensorSplit needs %d values", n)
	case n <= 1 && p.TensorSplit != nil && len(p.TensorSplit) != n:
		return fmt.Errorf("hostplan: TensorSplit needs %d values", n)
	case p.Context <= 0:
		return errors.New("hostplan: Context must be > 0")
	}
	var sum float64
	for _, v := range p.TensorSplit {
		if !(v >= 0) || math.IsInf(v, 0) {
			return fmt.Errorf("hostplan: invalid tensor split value %v", v)
		}
		sum += v
	}
	if p.TensorSplit != nil && !(sum > 0) {
		return errors.New("hostplan: tensor split must have a positive sum")
	}
	if _, err := KVCacheBytes(m.KV, p.Context, cacheOrF16(p.CacheK), cacheOrF16(p.CacheV)); err != nil {
		return err
	}
	if cacheOrF16(p.CacheV).Quantized() && !p.FlashAttention {
		return fmt.Errorf("hostplan: a quantized V cache (%s) needs FlashAttention", p.CacheV)
	}
	if p.Experts != nil {
		if m.MoE == nil {
			return fmt.Errorf("%w: expert offload on a dense model", ErrNotMoE)
		}
		if p.Experts.CPUBlocks < 0 || p.Experts.CPUBlocks > m.Blocks {
			return fmt.Errorf("hostplan: expert CPUBlocks %d out of range", p.Experts.CPUBlocks)
		}
	}
	if p.Fallback != FallbackNone && p.Fallback != FallbackCPU {
		return fmt.Errorf("hostplan: unknown fallback %q", p.Fallback)
	}
	return nil
}

// Mode reports whether p runs on the CPU, fully on GPUs or both. It assumes
// p is valid for m.
func (p OffloadPlan) Mode(m ModelSpec) Mode {
	switch {
	case len(p.Devices) == 0 || p.GPULayers == 0:
		return ModeCPU
	case p.GPULayers > m.Blocks && !p.NoKVOffload && (p.Experts == nil || p.Experts.CPUBlocks == 0):
		return ModeGPU
	}
	return ModeHybrid
}

func formatFloat(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }

// Args validates p against m and renders it as llama-server flags, in a fixed
// order. It covers placement, context and cache types only; the model path,
// host, port and everything else are the host's.
func (p OffloadPlan) Args(m ModelSpec) ([]string, error) {
	if err := p.Validate(m); err != nil {
		return nil, err
	}
	var a []string
	if len(p.Devices) == 0 {
		a = append(a, "--device", "none", "--n-gpu-layers", "0")
	} else {
		a = append(a, "--device", strings.Join(p.Devices, ","), "--n-gpu-layers", strconv.Itoa(p.GPULayers))
		if p.SplitMode != "" {
			a = append(a, "--split-mode", string(p.SplitMode))
		}
		if p.TensorSplit != nil {
			parts := make([]string, len(p.TensorSplit))
			for i, v := range p.TensorSplit {
				parts[i] = formatFloat(v)
			}
			a = append(a, "--tensor-split", strings.Join(parts, ","))
		}
		a = append(a, "--main-gpu", strconv.Itoa(p.MainGPU))
		if p.NoKVOffload {
			a = append(a, "--no-kv-offload")
		}
	}
	a = append(a, "--ctx-size", strconv.Itoa(p.Context),
		"--cache-type-k", string(cacheOrF16(p.CacheK)),
		"--cache-type-v", string(cacheOrF16(p.CacheV)))
	if p.FlashAttention {
		a = append(a, "--flash-attn", "on")
	}
	if p.Experts != nil {
		a = append(a, p.Experts.Args()...)
	}
	return a, nil
}

// blockOwners returns, for each block, the index into p.Devices that holds it,
// or -1 for the host. Offloaded blocks are the last min(GPULayers, Blocks); with
// SplitLayer they are split into contiguous runs by TensorSplit (largest
// remainder, ties to the lower index).
func (p OffloadPlan) blockOwners(m ModelSpec) []int {
	own := make([]int, m.Blocks)
	n := min(p.GPULayers, m.Blocks)
	first := m.Blocks - n
	for i := range own {
		own[i] = -1
	}
	if n == 0 || len(p.Devices) == 0 {
		return own
	}
	counts := make([]int, len(p.Devices))
	if len(p.Devices) == 1 {
		counts[0] = n
	} else {
		var sum float64
		for _, v := range p.TensorSplit {
			sum += v
		}
		rem := n
		frac := make([]float64, len(p.Devices))
		for i, v := range p.TensorSplit {
			exact := float64(n) * v / sum
			counts[i] = int(exact)
			frac[i] = exact - float64(counts[i])
			rem -= counts[i]
		}
		order := make([]int, len(p.Devices))
		for i := range order {
			order[i] = i
		}
		slices.SortStableFunc(order, func(a, b int) int {
			switch {
			case frac[a] > frac[b]:
				return -1
			case frac[a] < frac[b]:
				return 1
			}
			return 0
		})
		for i := 0; rem > 0; i++ {
			counts[order[i%len(order)]]++
			rem--
		}
	}
	b := first
	for d, c := range counts {
		for j := 0; j < c; j++ {
			own[b] = d
			b++
		}
	}
	return own
}

// Memory estimates the bytes p places on each device and on the host, from
// m's declared sizes: block weights (experts of blocks below
// Experts.CPUBlocks on the host) and the KV cache of each block (on the
// block's device unless NoKVOffload). The output layer and other non-block
// weights are not included, wherever GPULayers puts them. host names the RAM
// device. The result
// is in Devices order with the host last, ready for Budget.Reserve. It is an
// estimate over declared inputs, not a measurement; compute buffers belong in
// each Device's Workspace. SplitRow is not modelled and returns an error.
func (p OffloadPlan) Memory(m ModelSpec, host string) ([]Request, error) {
	if err := p.Validate(m); err != nil {
		return nil, err
	}
	if p.SplitMode == SplitRow {
		return nil, errors.New("hostplan: memory estimate for split mode row is not modelled")
	}
	one := m.KV
	one.Layers = 1
	kvBlock, err := KVCacheBytes(one, p.Context, cacheOrF16(p.CacheK), cacheOrF16(p.CacheV))
	if err != nil {
		return nil, err
	}
	bytes := make([]int64, len(p.Devices)+1) // last = host
	hostIdx := len(p.Devices)
	add := func(i int, n int64) error {
		if n > math.MaxInt64-bytes[i] {
			return errors.New("hostplan: memory estimate overflows")
		}
		bytes[i] += n
		return nil
	}
	for b, d := range p.blockOwners(m) {
		at := d
		if at < 0 {
			at = hostIdx
		}
		w := m.BlockBytes
		if p.Experts != nil && m.MoE != nil && b < p.Experts.CPUBlocks && b >= m.MoE.DenseLeading && at != hostIdx {
			if err := add(hostIdx, m.MoE.ExpertBlockBytes); err != nil {
				return nil, err
			}
			w -= m.MoE.ExpertBlockBytes
		}
		if err := add(at, w); err != nil {
			return nil, err
		}
		kvAt := at
		if p.NoKVOffload {
			kvAt = hostIdx
		}
		if err := add(kvAt, kvBlock); err != nil {
			return nil, err
		}
	}
	out := make([]Request, 0, len(bytes))
	for i, d := range p.Devices {
		out = append(out, Request{Device: d, Bytes: bytes[i], Purpose: "llama-server " + d})
	}
	out = append(out, Request{Device: host, Bytes: bytes[hostIdx], Purpose: "llama-server host"})
	return out, nil
}

// CPUOnly returns p moved entirely to the CPU: the same context, cache types,
// flash attention setting and fallback, no devices, no offload.
func (p OffloadPlan) CPUOnly() OffloadPlan {
	return OffloadPlan{Context: p.Context, CacheK: p.CacheK, CacheV: p.CacheV, FlashAttention: p.FlashAttention, Fallback: p.Fallback}
}

// Resolve returns the plan to run when only the available devices are
// present. All of p.Devices available: p itself. Otherwise, with
// FallbackCPU: p.CPUOnly() and fellBack true. Otherwise an error wrapping
// ErrDeviceUnavailable that names the missing devices. It never substitutes
// another GPU, drops one device of a split or changes a precision.
func (p OffloadPlan) Resolve(available []string) (plan OffloadPlan, fellBack bool, err error) {
	var missing []string
	for _, d := range p.Devices {
		if !slices.Contains(available, d) {
			missing = append(missing, d)
		}
	}
	if len(missing) == 0 {
		return p, false, nil
	}
	if p.Fallback == FallbackCPU {
		return p.CPUOnly(), true, nil
	}
	return OffloadPlan{}, false, fmt.Errorf("%w: %s", ErrDeviceUnavailable, strings.Join(missing, ", "))
}
