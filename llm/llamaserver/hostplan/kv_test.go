package hostplan

import (
	"errors"
	"math"
	"testing"
)

// shape is a synthetic grouped-query-attention shape (32 layers, 8 KV heads of
// 128); the expected values below are the formula worked by hand.
var shape = KVShape{Layers: 32, KVHeads: 8, HeadDimK: 128, HeadDimV: 128}

func TestKVCacheBytes(t *testing.T) {
	cases := []struct {
		k, v CacheType
		ctx  int
		want int64
	}{
		// 32 layers * 4096 cells * (1024 K + 1024 V elements) * 2 bytes
		{CacheF16, CacheF16, 4096, 32 * 4096 * 2048 * 2},
		{CacheF32, CacheF32, 1, 32 * 2048 * 4},
		{CacheBF16, CacheF16, 1, 32 * 2048 * 2},
		// q8_0: 1024 elements = 32 blocks of 34 bytes
		{CacheQ8_0, CacheQ8_0, 4096, 32 * 4096 * 2 * 32 * 34},
		{CacheQ4_0, CacheF16, 2, 32 * 2 * (32*18 + 1024*2)},
		{CacheQ4_1, CacheQ5_0, 1, 32 * (32*20 + 32*22)},
		{CacheQ5_1, CacheIQ4NL, 1, 32 * (32*24 + 32*18)},
	}
	for _, c := range cases {
		got, err := KVCacheBytes(shape, c.ctx, c.k, c.v)
		if err != nil || got != c.want {
			t.Errorf("%s/%s ctx %d: got %d, %v; want %d", c.k, c.v, c.ctx, got, err, c.want)
		}
	}
	if !CacheQ8_0.Quantized() || CacheF16.Quantized() || CacheType("x").Quantized() {
		t.Fatal("Quantized")
	}
}

func TestKVCacheBytesRejects(t *testing.T) {
	if _, err := KVCacheBytes(shape, 0, CacheF16, CacheF16); err == nil {
		t.Error("zero context")
	}
	if _, err := KVCacheBytes(KVShape{Layers: 1, KVHeads: 1, HeadDimK: 1}, 1, CacheF16, CacheF16); err == nil {
		t.Error("zero head dim")
	}
	if _, err := KVCacheBytes(shape, 1, "q2_k", CacheF16); !errors.Is(err, ErrUnknownCacheType) {
		t.Errorf("unknown type err=%v", err)
	}
	// 3 heads of 40 = 120 elements: not a whole number of 32-element blocks.
	if _, err := KVCacheBytes(KVShape{Layers: 1, KVHeads: 3, HeadDimK: 40, HeadDimV: 40}, 1, CacheQ8_0, CacheF16); err == nil {
		t.Error("misaligned quantized row")
	}
	if _, err := KVCacheBytes(KVShape{Layers: math.MaxInt32, KVHeads: math.MaxInt32, HeadDimK: math.MaxInt32, HeadDimV: 1}, 1, CacheF32, CacheF32); err == nil {
		t.Error("overflow")
	}
	if _, err := KVCacheBytes(shape, math.MaxInt, CacheF32, CacheF32); err == nil {
		t.Error("context overflow")
	}
}

// MaxContext never changes the requested precision: an f16 cache that does
// not fit stays f16 with a smaller context.
func TestMaxContext(t *testing.T) {
	per, _ := TokenBytes(shape, CacheF16, CacheF16)
	for _, c := range []struct {
		avail int64
		want  int
	}{
		{0, 0},
		{per - 1, 0},
		{per, 1},
		{per*4096 + per - 1, 4096},
	} {
		got, err := MaxContext(c.avail, shape, CacheF16, CacheF16)
		if err != nil || got != c.want {
			t.Errorf("avail %d: got %d %v, want %d", c.avail, got, err, c.want)
		}
		if got > 0 {
			if b, _ := KVCacheBytes(shape, got, CacheF16, CacheF16); b > c.avail {
				t.Errorf("avail %d: %d cells need %d bytes", c.avail, got, b)
			}
		}
	}
	if _, err := MaxContext(-1, shape, CacheF16, CacheF16); err == nil {
		t.Error("negative avail")
	}
	if _, err := MaxContext(1, shape, "nope", CacheF16); err == nil {
		t.Error("bad type")
	}
	if n, _ := MaxContext(math.MaxInt64, KVShape{1, 1, 1, 1}, CacheF16, CacheF16); n != math.MaxInt32 {
		t.Errorf("clamp: %d", n)
	}
}

// The KV estimate plugs into a Budget: an over-budget cache is rejected, not
// shrunk or re-typed.
func TestKVReservation(t *testing.T) {
	need, _ := KVCacheBytes(shape, 8192, CacheF16, CacheF16) // 1 GiB by the formula
	b, _ := NewBudget(Device{ID: "CUDA0", Kind: KindVRAM, Capacity: need, Workspace: 1})
	_, err := b.Reserve(Request{Device: "CUDA0", Bytes: need, Purpose: "kv-cache"})
	if !errors.Is(err, ErrOverBudget) {
		t.Fatalf("err=%v", err)
	}
	n, _ := MaxContext(b.Usage()[0].Free, shape, CacheF16, CacheF16)
	fit, _ := KVCacheBytes(shape, n, CacheF16, CacheF16)
	if _, err := b.Reserve(Request{Device: "CUDA0", Bytes: fit, Purpose: "kv-cache"}); err != nil || n != 8191 {
		t.Fatalf("n=%d err=%v", n, err)
	}
}
