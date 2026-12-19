package hostplan

import (
	"errors"
	"fmt"
	"math"
)

// CacheType is a KV cache element type as llama-server's --cache-type-k and
// --cache-type-v flags name it.
type CacheType string

// Cache types with a known GGML storage size.
const (
	CacheF32   CacheType = "f32"
	CacheF16   CacheType = "f16"
	CacheBF16  CacheType = "bf16"
	CacheQ8_0  CacheType = "q8_0"
	CacheQ4_0  CacheType = "q4_0"
	CacheQ4_1  CacheType = "q4_1"
	CacheQ5_0  CacheType = "q5_0"
	CacheQ5_1  CacheType = "q5_1"
	CacheIQ4NL CacheType = "iq4_nl"
)

// typeSize is the GGML block layout of each type: block bytes per block
// elements.
var typeSize = map[CacheType]struct{ bytes, elems int64 }{
	CacheF32:   {4, 1},
	CacheF16:   {2, 1},
	CacheBF16:  {2, 1},
	CacheQ8_0:  {34, 32}, // fp16 scale + 32 int8
	CacheQ4_0:  {18, 32}, // fp16 scale + 32 nibbles
	CacheQ4_1:  {20, 32}, // fp16 scale and min + 32 nibbles
	CacheQ5_0:  {22, 32}, // fp16 scale + high bits + nibbles
	CacheQ5_1:  {24, 32},
	CacheIQ4NL: {18, 32},
}

// Quantized reports whether t is a block-quantized type.
func (t CacheType) Quantized() bool { return typeSize[t].elems > 1 }

// ErrUnknownCacheType reports a cache type without a known size.
var ErrUnknownCacheType = errors.New("hostplan: unknown cache type")

// KVShape declares the attention shape of a model, as read by the host from
// its GGUF metadata (attention.head_count_kv, key_length, value_length,
// block_count).
type KVShape struct {
	// Layers is the number of layers that keep a KV cache.
	Layers int
	// KVHeads is the number of key/value heads (fewer than query heads with
	// grouped-query attention).
	KVHeads int
	// HeadDimK and HeadDimV are the key and value head sizes.
	HeadDimK int
	HeadDimV int
}

func (s KVShape) validate() error {
	if s.Layers <= 0 || s.KVHeads <= 0 || s.HeadDimK <= 0 || s.HeadDimV <= 0 {
		return fmt.Errorf("hostplan: KV shape fields must be > 0: %+v", s)
	}
	return nil
}

// rowBytes is the size of one token's K or V row in one layer.
func rowBytes(elems int64, t CacheType) (int64, error) {
	ts, ok := typeSize[t]
	if !ok {
		return 0, fmt.Errorf("%w: %q", ErrUnknownCacheType, t)
	}
	if elems%ts.elems != 0 {
		return 0, fmt.Errorf("hostplan: cache type %s needs a row size divisible by %d, got %d", t, ts.elems, elems)
	}
	if elems > math.MaxInt64/ts.bytes {
		return 0, errors.New("hostplan: KV row size overflows")
	}
	return elems / ts.elems * ts.bytes, nil
}

// TokenBytes is the KV cache size of one context cell (one token) over all
// layers, for key type k and value type v.
func TokenBytes(s KVShape, k, v CacheType) (int64, error) {
	if err := s.validate(); err != nil {
		return 0, err
	}
	kb, err := rowBytes(int64(s.KVHeads)*int64(s.HeadDimK), k)
	if err != nil {
		return 0, err
	}
	vb, err := rowBytes(int64(s.KVHeads)*int64(s.HeadDimV), v)
	if err != nil {
		return 0, err
	}
	per := kb + vb
	if per < 0 || per > math.MaxInt64/int64(s.Layers) {
		return 0, errors.New("hostplan: KV size overflows")
	}
	return per * int64(s.Layers), nil
}

// KVCacheBytes is the size of a standard-attention KV cache with context
// cells, keys stored as k and values as v. llama-server's -c is the total
// cell count shared by all its slots (--parallel).
//
// This is a formula over declared inputs, not a measurement. It does not
// cover sliding-window layers, MLA, recurrent state, the server's own
// padding of the context, or compute buffers (reserve those as Device
// Workspace).
func KVCacheBytes(s KVShape, context int, k, v CacheType) (int64, error) {
	if context <= 0 {
		return 0, errors.New("hostplan: context must be > 0")
	}
	per, err := TokenBytes(s, k, v)
	if err != nil {
		return 0, err
	}
	if per > math.MaxInt64/int64(context) {
		return 0, errors.New("hostplan: KV size overflows")
	}
	return per * int64(context), nil
}

// MaxContext returns the largest context whose KV cache (by KVCacheBytes)
// fits in avail bytes with exactly the types k and v. It never picks another
// type: when the answer is too small, choosing a smaller precision is the
// host's explicit decision. A result of 0 means not even one cell fits.
func MaxContext(avail int64, s KVShape, k, v CacheType) (int, error) {
	if avail < 0 {
		return 0, errors.New("hostplan: available bytes must be >= 0")
	}
	per, err := TokenBytes(s, k, v)
	if err != nil {
		return 0, err
	}
	n := avail / per
	if n > math.MaxInt32 {
		n = math.MaxInt32
	}
	return int(n), nil
}
