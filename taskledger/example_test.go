package taskledger_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"github.com/mkilijanek/Norma/taskledger"
)

// Example shows a host loading the current ledger at the start of a fresh
// session and selecting one unverified task to hand to the model. The prompt
// is built from the ledger file, never from a summary of an earlier
// conversation, and only the host's verifier marks a task verified.
func Example() {
	dir, _ := os.MkdirTemp("", "taskledger-example")
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "ledger.json") // chosen by the host

	// An earlier run defined the tasks and finished the first one.
	{
		s := taskledger.NewStore(path)
		l, _ := s.Add(0,
			taskledger.Definition{ID: "parse", Description: "Parse the config file"},
			taskledger.Definition{ID: "validate", Description: "Reject unknown config keys"},
		)
		l, _ = s.Verify(context.Background(), l.Revision, "parse",
			func(context.Context, taskledger.Task) ([]string, error) {
				return []string{"test:TestParse"}, nil // e.g. the host ran the tests
			})
		_, _ = s.Update(l.Revision, "validate", taskledger.StateRunning)
	}

	// Fresh session: load the ledger and pick the next unverified task.
	s := taskledger.NewStore(path)
	l, err := s.Load()
	if err != nil {
		fmt.Println("refusing to start:", err) // e.g. ErrCorrupt
		return
	}
	task, ok := l.Next()
	if !ok {
		fmt.Println("nothing to do")
		return
	}
	fmt.Printf("revision %d\n", l.Revision)
	fmt.Printf("prompt: Work on task %s: %s\n", task.ID, task.Description)
	// Output:
	// revision 3
	// prompt: Work on task validate: Reject unknown config keys
}
