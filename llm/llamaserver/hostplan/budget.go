package hostplan

import (
	"errors"
	"fmt"
	"math"
	"sync"
)

// Kind is the memory kind of a budgeted device.
type Kind string

const (
	// KindRAM is host memory (the whole machine or one NUMA node).
	KindRAM Kind = "ram"
	// KindVRAM is the dedicated memory of one GPU. GPUs never pool their
	// memory in a Budget: each one is its own device.
	KindVRAM Kind = "vram"
)

// Device declares one memory pool of a Budget. All sizes are bytes declared
// by the host (from a datasheet, the driver or its own measurement); the
// Budget does not measure anything.
type Device struct {
	// ID names the device, e.g. "ram", "numa0" or "CUDA0". It must be unique
	// within a Budget and non-empty.
	ID string
	// Kind is the memory kind.
	Kind Kind
	// Capacity is the declared size of the pool. It must be > 0.
	Capacity int64
	// Workspace is held back for the backend's own scratch and compute
	// buffers and is never handed out: at most Capacity - Workspace bytes can
	// be reserved. It must be in [0, Capacity).
	Workspace int64
}

// Request asks for Bytes on one device.
type Request struct {
	Device string
	Bytes  int64
	// Purpose labels the request in errors and usage reports, e.g.
	// "weights", "kv-cache" or "slot-state". It is not interpreted.
	Purpose string
}

// ErrOverBudget reports that a reservation does not fit. The concrete error
// is an *OverBudgetError.
var ErrOverBudget = errors.New("hostplan: over budget")

// ErrUnknownDevice reports a request for a device the Budget does not have.
var ErrUnknownDevice = errors.New("hostplan: unknown device")

// OverBudgetError describes the first device a reservation did not fit on.
// Nothing was reserved: the caller decides what to change (a smaller
// context, another placement, a different precision), never the Budget.
type OverBudgetError struct {
	Device  string
	Purpose string // the purpose of the request that crossed the limit
	// Requested is the total the reservation asked for on Device.
	Requested int64
	// Free is what was still reservable on Device (capacity minus workspace
	// minus current reservations).
	Free int64
}

func (e *OverBudgetError) Error() string {
	return fmt.Sprintf("hostplan: over budget on %s: %s needs %d bytes, %d free", e.Device, e.Purpose, e.Requested, e.Free)
}

// Is makes errors.Is(err, ErrOverBudget) true.
func (e *OverBudgetError) Is(target error) bool { return target == ErrOverBudget }

// Budget is a RAM/VRAM accountant for the memory a host plans to give a
// llama-server (model weights, KV cache, saved slot state). Reservations are
// all-or-nothing and released explicitly. It is safe for concurrent use.
type Budget struct {
	mu    sync.Mutex
	order []string
	devs  map[string]*devState
}

type devState struct {
	dev      Device
	reserved int64
	count    int
}

// NewBudget validates devices and returns an empty Budget over them.
func NewBudget(devices ...Device) (*Budget, error) {
	if len(devices) == 0 {
		return nil, errors.New("hostplan: a budget needs at least one device")
	}
	b := &Budget{devs: make(map[string]*devState, len(devices))}
	for _, d := range devices {
		switch {
		case d.ID == "":
			return nil, errors.New("hostplan: device ID is empty")
		case d.Kind != KindRAM && d.Kind != KindVRAM:
			return nil, fmt.Errorf("hostplan: device %s: unknown kind %q", d.ID, d.Kind)
		case d.Capacity <= 0:
			return nil, fmt.Errorf("hostplan: device %s: capacity must be > 0", d.ID)
		case d.Workspace < 0 || d.Workspace >= d.Capacity:
			return nil, fmt.Errorf("hostplan: device %s: workspace must be in [0, capacity)", d.ID)
		}
		if _, dup := b.devs[d.ID]; dup {
			return nil, fmt.Errorf("hostplan: duplicate device %s", d.ID)
		}
		b.devs[d.ID] = &devState{dev: d}
		b.order = append(b.order, d.ID)
	}
	return b, nil
}

// Reservation is a granted set of requests. Release returns it.
type Reservation struct {
	b        *Budget
	reqs     []Request
	released bool // guarded by b.mu
}

// Requests returns a copy of the granted requests.
func (r *Reservation) Requests() []Request { return append([]Request(nil), r.reqs...) }

// Release returns the reserved bytes. It reports false, and does nothing, when
// the reservation was already released.
func (r *Reservation) Release() bool {
	r.b.mu.Lock()
	defer r.b.mu.Unlock()
	if r.released {
		return false
	}
	r.released = true
	for _, q := range r.reqs {
		st := r.b.devs[q.Device]
		st.reserved -= q.Bytes
		st.count--
	}
	return true
}

// Reserve grants every request or none. Requests for the same device are
// added up. It fails with an error wrapping ErrUnknownDevice for an unknown
// device, with an *OverBudgetError (errors.Is ErrOverBudget) when a device's
// total does not fit, and with a plain error for a negative size. A request
// of 0 bytes is granted and counted.
func (b *Budget) Reserve(reqs ...Request) (*Reservation, error) {
	if len(reqs) == 0 {
		return nil, errors.New("hostplan: empty reservation")
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	want := map[string]int64{}
	for _, q := range reqs {
		st, ok := b.devs[q.Device]
		if !ok {
			return nil, fmt.Errorf("%w: %q", ErrUnknownDevice, q.Device)
		}
		if q.Bytes < 0 {
			return nil, fmt.Errorf("hostplan: %s on %s: negative size", q.Purpose, q.Device)
		}
		free := st.dev.Capacity - st.dev.Workspace - st.reserved
		prior := want[q.Device] // <= free, so free-prior cannot overflow
		if q.Bytes > free-prior {
			req := q.Bytes
			if req <= math.MaxInt64-prior {
				req += prior
			}
			return nil, &OverBudgetError{Device: q.Device, Purpose: q.Purpose, Requested: req, Free: free}
		}
		want[q.Device] = prior + q.Bytes
	}
	for _, q := range reqs {
		st := b.devs[q.Device]
		st.reserved += q.Bytes
		st.count++
	}
	return &Reservation{b: b, reqs: append([]Request(nil), reqs...)}, nil
}

// Usage is a snapshot of one device's accounting.
type Usage struct {
	Device Device
	// Reserved is the sum of live reservations.
	Reserved int64
	// Free is Capacity - Workspace - Reserved.
	Free int64
	// Requests is the number of live requests on the device.
	Requests int
}

// Usage returns a snapshot of every device in declaration order.
func (b *Budget) Usage() []Usage {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]Usage, 0, len(b.order))
	for _, id := range b.order {
		st := b.devs[id]
		out = append(out, Usage{
			Device:   st.dev,
			Reserved: st.reserved,
			Free:     st.dev.Capacity - st.dev.Workspace - st.reserved,
			Requests: st.count,
		})
	}
	return out
}
