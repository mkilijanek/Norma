package hostplan

import (
	"errors"
	"math"
	"sync"
	"testing"
)

// All sizes in these tests are synthetic declared values, not measurements.

func testBudget(t *testing.T) *Budget {
	t.Helper()
	b, err := NewBudget(
		Device{ID: "ram", Kind: KindRAM, Capacity: 1000, Workspace: 100},
		Device{ID: "CUDA0", Kind: KindVRAM, Capacity: 500, Workspace: 50},
	)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func usageOf(t *testing.T, b *Budget, id string) Usage {
	t.Helper()
	for _, u := range b.Usage() {
		if u.Device.ID == id {
			return u
		}
	}
	t.Fatalf("no device %s", id)
	return Usage{}
}

func TestNewBudgetRejects(t *testing.T) {
	for name, devs := range map[string][]Device{
		"none":            nil,
		"empty id":        {{Kind: KindRAM, Capacity: 1}},
		"bad kind":        {{ID: "x", Kind: "disk", Capacity: 1}},
		"zero capacity":   {{ID: "x", Kind: KindRAM}},
		"neg workspace":   {{ID: "x", Kind: KindRAM, Capacity: 10, Workspace: -1}},
		"workspace = cap": {{ID: "x", Kind: KindRAM, Capacity: 10, Workspace: 10}},
		"duplicate":       {{ID: "x", Kind: KindRAM, Capacity: 10}, {ID: "x", Kind: KindVRAM, Capacity: 10}},
	} {
		if _, err := NewBudget(devs...); err == nil {
			t.Errorf("%s: want error", name)
		}
	}
}

func TestReserveRelease(t *testing.T) {
	b := testBudget(t)
	r, err := b.Reserve(Request{Device: "CUDA0", Bytes: 300, Purpose: "weights"}, Request{Device: "ram", Bytes: 900, Purpose: "weights"})
	if err != nil {
		t.Fatal(err)
	}
	if u := usageOf(t, b, "CUDA0"); u.Reserved != 300 || u.Free != 150 || u.Requests != 1 {
		t.Fatalf("CUDA0 usage %+v", u)
	}
	if u := usageOf(t, b, "ram"); u.Reserved != 900 || u.Free != 0 {
		t.Fatalf("ram usage %+v", u)
	}
	// The workspace is never handed out.
	_, err = b.Reserve(Request{Device: "CUDA0", Bytes: 151, Purpose: "kv-cache"})
	var ob *OverBudgetError
	if !errors.As(err, &ob) || !errors.Is(err, ErrOverBudget) {
		t.Fatalf("err=%v", err)
	}
	if ob.Device != "CUDA0" || ob.Purpose != "kv-cache" || ob.Requested != 151 || ob.Free != 150 {
		t.Fatalf("over budget %+v", ob)
	}
	if _, err := b.Reserve(Request{Device: "CUDA0", Bytes: 150, Purpose: "kv-cache"}); err != nil {
		t.Fatalf("exact fit: %v", err)
	}
	if got := r.Requests(); len(got) != 2 || got[0].Bytes != 300 {
		t.Fatalf("requests %+v", got)
	}
	if !r.Release() || r.Release() {
		t.Fatal("release must succeed once")
	}
	if u := usageOf(t, b, "ram"); u.Reserved != 0 || u.Free != 900 || u.Requests != 0 {
		t.Fatalf("after release %+v", u)
	}
}

// A reservation is all-or-nothing: one failing part leaves nothing reserved.
func TestReserveAtomic(t *testing.T) {
	b := testBudget(t)
	for name, reqs := range map[string][]Request{
		"second over":   {{Device: "ram", Bytes: 10}, {Device: "CUDA0", Bytes: 451}},
		"sum over":      {{Device: "CUDA0", Bytes: 300}, {Device: "CUDA0", Bytes: 151}},
		"unknown":       {{Device: "ram", Bytes: 10}, {Device: "CUDA1", Bytes: 1}},
		"negative":      {{Device: "ram", Bytes: 10}, {Device: "ram", Bytes: -1}},
		"overflow sum":  {{Device: "ram", Bytes: 900}, {Device: "ram", Bytes: math.MaxInt64}},
		"empty request": nil,
	} {
		if _, err := b.Reserve(reqs...); err == nil {
			t.Errorf("%s: want error", name)
		}
		for _, u := range b.Usage() {
			if u.Reserved != 0 || u.Requests != 0 {
				t.Fatalf("%s: partial reservation %+v", name, u)
			}
		}
	}
	if _, err := b.Reserve(Request{Device: "nope", Bytes: 1}); !errors.Is(err, ErrUnknownDevice) {
		t.Fatalf("unknown err=%v", err)
	}
	_, err := b.Reserve(Request{Device: "ram", Bytes: 900, Purpose: "a"}, Request{Device: "ram", Bytes: math.MaxInt64, Purpose: "b"})
	var ob *OverBudgetError
	if !errors.As(err, &ob) || ob.Requested != math.MaxInt64 || ob.Purpose != "b" {
		t.Fatalf("overflow err=%v %+v", err, ob)
	}
}

func TestReserveConcurrent(t *testing.T) {
	b, err := NewBudget(Device{ID: "CUDA0", Kind: KindVRAM, Capacity: 1000, Workspace: 0})
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	var mu sync.Mutex
	var got []*Reservation
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if r, err := b.Reserve(Request{Device: "CUDA0", Bytes: 100}); err == nil {
				mu.Lock()
				got = append(got, r)
				mu.Unlock()
			} else if !errors.Is(err, ErrOverBudget) {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if len(got) != 10 {
		t.Fatalf("granted %d, want exactly 10", len(got))
	}
	for _, r := range got {
		wg.Add(1)
		go func() { defer wg.Done(); r.Release() }()
	}
	wg.Wait()
	if u := b.Usage()[0]; u.Reserved != 0 || u.Requests != 0 {
		t.Fatalf("after release %+v", u)
	}
}
