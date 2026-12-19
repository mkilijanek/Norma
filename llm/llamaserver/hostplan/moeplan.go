package hostplan

import (
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Expert placement for llama-server (NCE-008).
//
// llama-server stores all experts of one block in shared tensors
// (blk.N.ffn_{gate,up,down}_exps), so it can place experts per block, not per
// expert: --n-cpu-moe N keeps the expert tensors of blocks 0..N-1 in host
// memory, and --override-tensor PATTERN=BUFFER places tensors whose name
// matches PATTERN. A per-expert cache like the one Simulate models would need
// backend internals (ADR 0002 option (b)). The flag names and tensor names
// here follow the llama.cpp documentation and have not been checked against a
// pinned build.

// ErrNotMoE reports a model without experts. The host then plans it as a
// dense model; nothing MoE-specific is emitted.
var ErrNotMoE = errors.New("hostplan: model has no experts")

// MoEModel declares a model's mixture-of-experts layout, as read by the host
// from its GGUF metadata.
type MoEModel struct {
	// Blocks is the number of transformer blocks (block_count).
	Blocks int
	// DenseLeading is the number of leading blocks without experts.
	DenseLeading int
	// Experts and TopK are expert_count and expert_used_count; 0 means the
	// model is dense.
	Experts, TopK int
	// ExpertBlockBytes is the declared size of one block's expert tensors.
	// It must be known (> 0); it is never guessed.
	ExpertBlockBytes int64
}

func (m MoEModel) validate() error {
	if m.Experts == 0 || m.TopK == 0 {
		return ErrNotMoE
	}
	switch {
	case m.Experts < 0 || m.TopK < 0 || m.TopK > m.Experts:
		return fmt.Errorf("hostplan: MoE model needs 0 < TopK <= Experts, got %d of %d", m.TopK, m.Experts)
	case m.Blocks <= 0 || m.DenseLeading < 0 || m.DenseLeading >= m.Blocks:
		return fmt.Errorf("hostplan: MoE model needs 0 <= DenseLeading < Blocks, got %d of %d", m.DenseLeading, m.Blocks)
	case m.ExpertBlockBytes <= 0:
		return errors.New("hostplan: MoE model ExpertBlockBytes must be declared (> 0)")
	}
	return nil
}

// ExpertOffload keeps the expert tensors of blocks 0..CPUBlocks-1 in host
// memory (llama-server --n-cpu-moe). The router, its selections and weights
// are untouched; only where the expert weights live changes.
type ExpertOffload struct {
	CPUBlocks int
}

// PlanExpertOffload returns the smallest offload whose GPU-resident expert
// tensors fit in gpuFree bytes (the VRAM the host has left for experts after
// dense weights, KV cache and workspace). It keeps the later blocks' experts
// on the GPU, as --n-cpu-moe does. A dense model returns ErrNotMoE.
func PlanExpertOffload(m MoEModel, gpuFree int64) (ExpertOffload, error) {
	if err := m.validate(); err != nil {
		return ExpertOffload{}, err
	}
	moe := int64(m.Blocks - m.DenseLeading)
	fit := max(gpuFree, 0) / m.ExpertBlockBytes // whole blocks that fit
	if fit >= moe {
		return ExpertOffload{}, nil
	}
	return ExpertOffload{CPUBlocks: m.DenseLeading + int(moe-fit)}, nil
}

// Memory returns the declared expert bytes in host memory and on the GPU
// under o.
func (o ExpertOffload) Memory(m MoEModel) (host, gpu int64, err error) {
	if err := m.validate(); err != nil {
		return 0, 0, err
	}
	if o.CPUBlocks < 0 || o.CPUBlocks > m.Blocks {
		return 0, 0, fmt.Errorf("hostplan: CPUBlocks %d out of range", o.CPUBlocks)
	}
	onCPU := int64(max(0, o.CPUBlocks-m.DenseLeading))
	total := int64(m.Blocks - m.DenseLeading)
	return onCPU * m.ExpertBlockBytes, (total - onCPU) * m.ExpertBlockBytes, nil
}

// Args returns the llama-server flags for o: none when every expert stays on
// the GPU.
func (o ExpertOffload) Args() []string {
	if o.CPUBlocks <= 0 {
		return nil
	}
	return []string{"--n-cpu-moe", strconv.Itoa(o.CPUBlocks)}
}

var bufferTypeRE = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9_]*$`)

// ExpertOverrideArgs places the expert tensors of exactly the given blocks on
// buffer (for example "CPU" or "CUDA0") with one --override-tensor flag, for
// placements --n-cpu-moe cannot express. Blocks must be non-negative; they are
// sorted and deduplicated. No blocks yields no flags.
func ExpertOverrideArgs(blocks []int, buffer string) ([]string, error) {
	if !bufferTypeRE.MatchString(buffer) {
		return nil, fmt.Errorf("hostplan: invalid buffer type %q", buffer)
	}
	if len(blocks) == 0 {
		return nil, nil
	}
	bs := slices.Clone(blocks)
	slices.Sort(bs)
	bs = slices.Compact(bs)
	parts := make([]string, len(bs))
	for i, b := range bs {
		if b < 0 {
			return nil, fmt.Errorf("hostplan: negative block %d", b)
		}
		parts[i] = strconv.Itoa(b)
	}
	return []string{"--override-tensor", `blk\.(` + strings.Join(parts, "|") + `)\.ffn_(up|down|gate)_exps=` + buffer}, nil
}
