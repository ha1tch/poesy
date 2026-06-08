package context_test

import (
	"strings"
	"testing"

	"github.com/ha1tch/poesy/internal/chat"
	ctx "github.com/ha1tch/poesy/internal/context"
)

func cfg(limit int) ctx.WindowConfig {
	return ctx.WindowConfig{
		ContextLimit:    limit,
		SafetyMargin:    100,
		RecentExchanges: 2,
	}
}

func msgs(contents ...string) []chat.APIMessage {
	roles := []string{"system", "user", "assistant", "user", "assistant",
		"user", "assistant", "user", "assistant", "user", "assistant"}
	out := make([]chat.APIMessage, len(contents))
	for i, c := range contents {
		role := "user"
		if i < len(roles) {
			role = roles[i]
		}
		out[i] = chat.APIMessage{Role: role, Content: c}
	}
	return out
}

func TestFastPath_NoTrimNeeded(t *testing.T) {
	m := ctx.NewManager(cfg(10000))
	input := msgs("system", "hello", "world")
	result := m.Trim(input)
	if result.NeedsSummarisation {
		t.Fatal("expected no summarisation needed for small input")
	}
	if len(result.Messages) != len(input) {
		t.Fatalf("expected %d messages, got %d", len(input), len(result.Messages))
	}
}

func TestTrim_PreservesSystemPrompt(t *testing.T) {
	// Build a large history that exceeds the tiny context limit.
	bigContent := strings.Repeat("x", 500)
	history := []chat.APIMessage{
		{Role: "system", Content: "be helpful"},
		{Role: "user", Content: bigContent},
		{Role: "assistant", Content: bigContent},
		{Role: "user", Content: bigContent},
		{Role: "assistant", Content: bigContent},
		{Role: "user", Content: "latest question"},
		{Role: "assistant", Content: "latest answer"},
	}

	m := ctx.NewManager(ctx.WindowConfig{
		ContextLimit:    400,
		SafetyMargin:    50,
		RecentExchanges: 1,
	})

	result := m.Trim(history)

	if result.Messages[0].Role != "system" {
		t.Fatal("system prompt must be first message")
	}
	if result.Messages[0].Content != "be helpful" {
		t.Fatal("system prompt content must be preserved")
	}
}

func TestTrim_PreservesRecentTail(t *testing.T) {
	bigContent := strings.Repeat("x", 500)
	history := []chat.APIMessage{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: bigContent},
		{Role: "assistant", Content: bigContent},
		{Role: "user", Content: "recent question"},
		{Role: "assistant", Content: "recent answer"},
	}

	m := ctx.NewManager(ctx.WindowConfig{
		ContextLimit:    300,
		SafetyMargin:    50,
		RecentExchanges: 1,
	})

	result := m.Trim(history)

	// The tail (recent question + recent answer) must be present.
	found := false
	for _, msg := range result.Messages {
		if msg.Content == "recent question" {
			found = true
			break
		}
	}
	if !found {
		t.Fatal("recent tail messages must be preserved after trim")
	}
}

func TestTrim_NeedsSummarisationWhenExcess(t *testing.T) {
	bigContent := strings.Repeat("x", 500)
	history := []chat.APIMessage{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: bigContent},
		{Role: "assistant", Content: bigContent},
		{Role: "user", Content: bigContent},
		{Role: "assistant", Content: bigContent},
		{Role: "user", Content: "last"},
		{Role: "assistant", Content: "reply"},
	}

	m := ctx.NewManager(ctx.WindowConfig{
		ContextLimit:    300,
		SafetyMargin:    50,
		RecentExchanges: 1,
	})

	result := m.Trim(history)

	if !result.NeedsSummarisation {
		t.Fatal("expected NeedsSummarisation=true for large history")
	}
	if len(result.ToSummarise) == 0 {
		t.Fatal("expected ToSummarise to be non-empty")
	}
}

func TestInjectSummary_Position(t *testing.T) {
	window := []chat.APIMessage{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: "recent"},
	}

	injected := ctx.InjectSummary(window, "earlier stuff happened")

	if injected[0].Role != "system" || injected[0].Content != "sys" {
		t.Fatal("position 0 must be original system prompt")
	}
	if injected[1].Role != "system" {
		t.Fatal("position 1 must be the injected summary (role=system)")
	}
	if !strings.Contains(injected[1].Content, "earlier stuff happened") {
		t.Fatal("injected summary must contain the summary text")
	}
	if injected[2].Content != "recent" {
		t.Fatal("original tail must follow the injection")
	}
}

func TestHeuristicEstimator(t *testing.T) {
	e := ctx.HeuristicEstimator{}
	// 35 chars → expect ~10 tokens (35/3.5 = 10)
	text := strings.Repeat("a", 35)
	got := e.Estimate(text)
	if got < 9 || got > 12 {
		t.Fatalf("expected ~10 tokens for 35 chars, got %d", got)
	}

	// Empty string
	if e.Estimate("") != 0 {
		t.Fatal("empty string must estimate 0 tokens")
	}
}
