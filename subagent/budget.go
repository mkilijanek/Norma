package subagent

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/mkilijanek/Norma/llm"
)

// ErrBudgetExhausted is the cause of a StatusSkipped outcome when a shared
// Budget refused to admit a child run. The wrapped message names the limit.
var ErrBudgetExhausted = errors.New("subagent: work budget exhausted")

// BudgetLimits are the hard limits of a shared Budget. A zero field is off.
type BudgetLimits struct {
	// MaxLaunches caps how many child runs the budget admits in total.
	MaxLaunches int
	// MaxTurns caps the child turns (harness.Terminal.Turns) of all admitted
	// runs together. A run reserves its turn allowance when it is admitted:
	// Definition.MaxTurns, cut to what is left, or everything that is left when
	// the definition sets no limit, which leaves nothing for runs admitted while
	// it is in flight. The unused part is returned when the run settles.
	MaxTurns int
	// Deadline is the wall-clock time after which no child run is admitted.
	// It is also set on the context of every admitted run, so a run still in
	// flight at the deadline is cut off and ends with StatusTimeout.
	Deadline time.Time
}

// BudgetUsage is a snapshot of what a Budget has admitted and observed.
type BudgetUsage struct {
	Launches int // child runs admitted, including those still in flight
	Skipped  int // child runs refused
	Turns    int // turns of settled runs
	// Usage is the summed token usage (Outcome.Usage) of settled runs. It is
	// observed after the model calls were made, so it is attribution only: a
	// Budget has no token limit and does not cap tokens before inference.
	Usage llm.Usage
}

// Budget is a host-owned, opt-in work budget shared by every child run it is
// attached to (Config.Budget, coordinator.Config.Budget). Admission is atomic:
// a run that is refused never starts, never fires the SubagentStart hook and
// ends with StatusSkipped and ErrBudgetExhausted. An admitted run carries the
// budget on its context, so children it delegates to (at any depth) are charged
// to it as well, whatever Budget their own Config names; a nested Config can
// add limits but cannot reset them. A Budget is safe for concurrent use; use
// separate Budgets for independent runs.
type Budget struct {
	limits BudgetLimits

	mu            sync.Mutex
	launches      int
	skipped       int
	turnsUsed     int
	turnsReserved int
	usage         llm.Usage
}

// NewBudget returns a Budget enforcing limits.
func NewBudget(limits BudgetLimits) *Budget {
	return &Budget{limits: limits}
}

// Limits returns the budget's limits.
func (b *Budget) Limits() BudgetLimits { return b.limits }

// Usage returns a snapshot of the budget's counters.
func (b *Budget) Usage() BudgetUsage {
	b.mu.Lock()
	defer b.mu.Unlock()
	return BudgetUsage{Launches: b.launches, Skipped: b.skipped, Turns: b.turnsUsed, Usage: b.usage}
}

// reserve admits one run wanting up to want turns (0 = no limit of its own).
// It returns the turns granted (0 = no limit) or an error wrapping
// ErrBudgetExhausted.
func (b *Budget) reserve(want int, now time.Time) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	l := b.limits
	var err error
	switch {
	case !l.Deadline.IsZero() && !now.Before(l.Deadline):
		err = fmt.Errorf("%w: deadline %s passed", ErrBudgetExhausted, l.Deadline.Format(time.RFC3339))
	case l.MaxLaunches > 0 && b.launches >= l.MaxLaunches:
		err = fmt.Errorf("%w: launch limit %d reached", ErrBudgetExhausted, l.MaxLaunches)
	case l.MaxTurns > 0 && b.turnsUsed+b.turnsReserved >= l.MaxTurns:
		err = fmt.Errorf("%w: turn limit %d reached", ErrBudgetExhausted, l.MaxTurns)
	}
	if err != nil {
		b.skipped++
		return 0, err
	}
	b.launches++
	got := want
	if l.MaxTurns > 0 {
		if left := l.MaxTurns - b.turnsUsed - b.turnsReserved; got == 0 || got > left {
			got = left
		}
		b.turnsReserved += got
	}
	return got, nil
}

// unreserve undoes a reserve whose run was then refused by another budget.
func (b *Budget) unreserve(reserved int) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.launches--
	b.skipped++
	if b.limits.MaxTurns > 0 {
		b.turnsReserved -= reserved
	}
}

// settle releases a run's reservation and charges what it used.
func (b *Budget) settle(reserved, turns int, usage llm.Usage) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.limits.MaxTurns > 0 {
		b.turnsReserved -= reserved
	}
	b.turnsUsed += turns
	b.usage.Add(usage)
}

const budgetsKey ctxKey = 1

// budgetsFrom returns the budgets an enclosing run attached to ctx.
func budgetsFrom(ctx context.Context) []*Budget {
	v, _ := ctx.Value(budgetsKey).([]*Budget)
	return v
}

// admission is a run's reservation across every budget that applies to it.
type admission struct {
	budgets  []*Budget
	reserved []int
	turns    int // turns granted to the run (0 = no budget turn limit)
}

// admit reserves a run wanting up to want turns on the budgets inherited from
// ctx plus own (when not already among them). It refuses any run whose ctx is
// already done; otherwise, with no budget, it admits the run unchanged. A
// refusal by any budget rolls back the others.
func admit(ctx context.Context, own *Budget, want int) (*admission, error) {
	inherited := budgetsFrom(ctx)
	budgets := inherited
	if own != nil && !containsBudget(inherited, own) {
		budgets = append(append(make([]*Budget, 0, len(inherited)+1), inherited...), own)
	}
	// A context that is already done starts nothing, budget or not.
	if err := ctx.Err(); err != nil {
		for _, b := range budgets {
			b.mu.Lock()
			b.skipped++
			b.mu.Unlock()
		}
		return nil, err
	}
	a := &admission{budgets: budgets, turns: want}
	if len(budgets) == 0 {
		return a, nil
	}
	now := time.Now()
	for i, b := range budgets {
		got, err := b.reserve(a.turns, now)
		if err != nil {
			for j := 0; j < i; j++ {
				budgets[j].unreserve(a.reserved[j])
			}
			// The budgets after i never saw the request; count the refusal there too.
			for _, rest := range budgets[i+1:] {
				rest.mu.Lock()
				rest.skipped++
				rest.mu.Unlock()
			}
			return nil, err
		}
		a.reserved = append(a.reserved, got)
		a.turns = got
	}
	return a, nil
}

// context returns the run's context: carrying its budgets for nested runs and
// bounded by the earliest budget deadline. A run with no budget gets ctx back.
func (a *admission) context(ctx context.Context) (context.Context, context.CancelFunc) {
	if len(a.budgets) == 0 {
		return ctx, func() {}
	}
	ctx = context.WithValue(ctx, budgetsKey, a.budgets)
	var deadline time.Time
	for _, b := range a.budgets {
		if d := b.limits.Deadline; !d.IsZero() && (deadline.IsZero() || d.Before(deadline)) {
			deadline = d
		}
	}
	if deadline.IsZero() {
		return ctx, func() {}
	}
	return context.WithDeadline(ctx, deadline)
}

// settle releases the reservation on every budget and charges the run's turns
// and token usage.
func (a *admission) settle(turns int, usage llm.Usage) {
	for i, b := range a.budgets {
		b.settle(a.reserved[i], turns, usage)
	}
}

func containsBudget(bs []*Budget, b *Budget) bool {
	for _, x := range bs {
		if x == b {
			return true
		}
	}
	return false
}
