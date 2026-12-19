package repair_test

import (
	"context"
	"fmt"
	"os"

	"github.com/mkilijanek/Norma/eval"
	"github.com/mkilijanek/Norma/harness"
	"github.com/mkilijanek/Norma/llm"
	"github.com/mkilijanek/Norma/permission"
	"github.com/mkilijanek/Norma/repair"
	"github.com/mkilijanek/Norma/tool"
)

// Example runs a bounded repair loop offline. The scripted model claims
// success on its first attempt but writes the wrong content; the host's
// verifier checks the file, rejects the attempt and feeds its finding back as
// data, and the second attempt passes.
func Example() {
	dir, _ := os.MkdirTemp("", "repair-example")
	defer os.RemoveAll(dir)

	// One scripted model conversation per attempt (no network, no API key).
	scripts := [][][]llm.StreamEvent{
		{eval.ToolTurn("c1", "Write", `{"file_path":"greeting.txt","content":"hi"}`), eval.TextTurn("Done!")},
		{eval.ToolTurn("c1", "Write", `{"file_path":"greeting.txt","content":"hello"}`), eval.TextTurn("Fixed.")},
	}
	loop := &repair.Loop{
		MaxAttempts: 3, // explicit bound
		Generate: repair.QueryGenerator(func(a repair.Attempt) (harness.QueryInput, harness.QueryDeps, error) {
			prompt := "Write hello to greeting.txt."
			if fb := repair.FeedbackText(a); fb != "" {
				prompt += "\n\n" + fb
			}
			return harness.QueryInput{
				Messages:       []llm.Message{llm.UserText(prompt)},
				Provider:       eval.NewScriptedProvider(scripts[a.Number-1]...),
				Tools:          tool.NewRegistry(tool.NewWrite()),
				PermissionMode: permission.ModeBypass,
				WorkingDir:     dir,
			}, harness.QueryDeps{}, nil
		}),
		// The verifier looks at the file, never at the model's "Done!".
		Verify: func(context.Context, repair.Attempt, *harness.Terminal) (repair.Verdict, error) {
			fx := &eval.Fixture{Dir: dir}
			return repair.FromAssertions([]eval.Assertion{eval.FileEquals(fx, "greeting.txt", "hello")}), nil
		},
	}

	res, err := loop.Run(context.Background())
	if err != nil {
		fmt.Println("invalid loop:", err)
		return
	}
	for _, a := range res.Attempts {
		fmt.Printf("attempt %d: %s\n", a.Number, a.Status)
		if a.Feedback != "" {
			fmt.Println(a.Feedback)
		}
	}
	fmt.Println("result:", res.Status, res.Evidence)
	// Output:
	// attempt 1: needs_repair
	// failed checks:
	// - file greeting.txt has expected content: got "hi"
	// attempt 2: verified
	// result: verified [assert:file greeting.txt has expected content]
}
