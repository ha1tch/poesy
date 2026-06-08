package commands_test

import (
	"strings"
	"testing"
	"time"

	"github.com/ha1tch/poesy/internal/commands"
	chatpkg "github.com/ha1tch/poesy/internal/chat"
)

func newCtx() *commands.Context {
	now := time.Now().UTC()
	sess := &chatpkg.Session{
		ID:        "test",
		CreatedAt: now,
		UpdatedAt: now,
		Messages: []chatpkg.Message{
			{Role: chatpkg.RoleSystem, Content: "You are helpful.", SentAt: now},
			{Role: chatpkg.RoleUser, Content: "Hello", SentAt: now},
			{Role: chatpkg.RoleAssistant, Content: "Hi there!", SentAt: now},
		},
	}
	return &commands.Context{
		SessionName:  "test",
		ProviderName: "ollama",
		ModelName:    "llama3.2:1b",
		Session:      sess,
		ExportJSON:   func() ([]byte, error) { return []byte(`{"id":"test"}`), nil },
	}
}

func newEmptyCtx() *commands.Context {
	now := time.Now().UTC()
	return &commands.Context{
		SessionName:  "empty",
		ProviderName: "ollama",
		ModelName:    "llama3.2:1b",
		Session:      &chatpkg.Session{ID: "empty", CreatedAt: now, UpdatedAt: now},
		ExportJSON:   func() ([]byte, error) { return []byte(`{}`), nil },
	}
}

func TestDispatch_NotACommand(t *testing.T) {
	ctx := newCtx()
	_, isCmd := commands.Dispatch(ctx, "hello world")
	if isCmd {
		t.Fatal("expected false for non-command input")
	}
}

func TestDispatch_UnknownCommand(t *testing.T) {
	ctx := newCtx()
	result, isCmd := commands.Dispatch(ctx, "/foobar")
	if !isCmd {
		t.Fatal("expected true for slash input")
	}
	if !strings.Contains(result.Output, "Unknown command") {
		t.Errorf("expected unknown command message, got: %q", result.Output)
	}
}

func TestHelp(t *testing.T) {
	ctx := newCtx()
	result, isCmd := commands.Dispatch(ctx, "/help")
	if !isCmd {
		t.Fatal("not recognised as command")
	}
	if !strings.Contains(result.Output, "/model") {
		t.Errorf("help output missing /model, got: %q", result.Output)
	}
	if !strings.Contains(result.Output, "/title") {
		t.Errorf("help output missing /title, got: %q", result.Output)
	}
}

func TestModel_Show(t *testing.T) {
	ctx := newCtx()
	result, _ := commands.Dispatch(ctx, "/model")
	if !strings.Contains(result.Output, "llama3.2:1b") {
		t.Errorf("expected model name in output, got: %q", result.Output)
	}
}

func TestModel_Change(t *testing.T) {
	ctx := newCtx()
	result, _ := commands.Dispatch(ctx, "/model mistral:7b")
	if result.Action != commands.ActionModelChanged {
		t.Fatalf("expected ActionModelChanged, got %v", result.Action)
	}
	if result.NewModel != "mistral:7b" {
		t.Errorf("expected NewModel=mistral:7b, got %q", result.NewModel)
	}
}

func TestSystem_Show(t *testing.T) {
	ctx := newCtx()
	result, _ := commands.Dispatch(ctx, "/system")
	if !strings.Contains(result.Output, "You are helpful.") {
		t.Errorf("expected system prompt in output, got: %q", result.Output)
	}
}

func TestSystem_Set(t *testing.T) {
	ctx := newCtx()
	_, _ = commands.Dispatch(ctx, "/system You are a pirate.")
	if ctx.Session.Messages[0].Content != "You are a pirate." {
		t.Errorf("system prompt not updated: %q", ctx.Session.Messages[0].Content)
	}
}

func TestTitle_Show_NoTitle(t *testing.T) {
	ctx := newCtx()
	result, isCmd := commands.Dispatch(ctx, "/title")
	if !isCmd {
		t.Fatal("not recognised as command")
	}
	// Falls back to session ID when no title is set.
	if !strings.Contains(result.Output, "test") {
		t.Errorf("expected session ID in title output, got: %q", result.Output)
	}
}

func TestTitle_Set(t *testing.T) {
	ctx := newCtx()
	result, isCmd := commands.Dispatch(ctx, "/title My Great Session")
	if !isCmd {
		t.Fatal("not recognised as command")
	}
	if result.Action != commands.ActionTitleChanged {
		t.Fatalf("expected ActionTitleChanged, got %v", result.Action)
	}
	if result.NewTitle != "My Great Session" {
		t.Errorf("expected NewTitle='My Great Session', got %q", result.NewTitle)
	}
	if !ctx.Session.TitleLocked {
		t.Error("expected TitleLocked=true after /title")
	}
	if ctx.Session.Title != "My Great Session" {
		t.Errorf("session title not updated: %q", ctx.Session.Title)
	}
}

func TestTitle_Set_SanitisesInput(t *testing.T) {
	ctx := newCtx()
	// Leading/trailing spaces and interior tab should be collapsed.
	result, _ := commands.Dispatch(ctx, "/title  Hello\tWorld  ")
	if result.Action != commands.ActionTitleChanged {
		t.Fatalf("expected ActionTitleChanged, got %v", result.Action)
	}
	if result.NewTitle != "Hello World" {
		t.Errorf("expected sanitised title 'Hello World', got %q", result.NewTitle)
	}
}

func TestTitle_Set_EmptyRejected(t *testing.T) {
	ctx := newCtx()
	// The dispatcher trims args, so "/title    " is equivalent to "/title" (show).
	// Verify it does NOT change the title.
	result, isCmd := commands.Dispatch(ctx, "/title    ")
	if !isCmd {
		t.Fatal("not recognised as command")
	}
	if result.Action == commands.ActionTitleChanged {
		t.Error("all-whitespace argument should not trigger ActionTitleChanged")
	}
}

func TestTitle_Show_Locked(t *testing.T) {
	ctx := newCtx()
	ctx.Session.Title = "Locked Title"
	ctx.Session.TitleLocked = true
	result, _ := commands.Dispatch(ctx, "/title")
	if !strings.Contains(result.Output, "manually set") {
		t.Errorf("expected '(manually set)' in output for locked title, got: %q", result.Output)
	}
}

func TestClear(t *testing.T) {
	ctx := newCtx()
	result, _ := commands.Dispatch(ctx, "/clear")
	if result.Action != commands.ActionClearHistory {
		t.Fatalf("expected ActionClearHistory, got %v", result.Action)
	}
	if len(ctx.Session.Messages) != 1 {
		t.Errorf("expected 1 message after clear, got %d", len(ctx.Session.Messages))
	}
}

func TestClear_ResultMessages(t *testing.T) {
	ctx := newCtx()
	result, _ := commands.Dispatch(ctx, "/clear")
	if result.Action != commands.ActionClearHistory {
		t.Fatalf("expected ActionClearHistory")
	}
	if len(result.Messages) != 1 {
		t.Fatalf("expected 1 message in Result.Messages, got %d", len(result.Messages))
	}
	if result.Messages[0].Role != chatpkg.RoleSystem {
		t.Errorf("Result.Messages[0] should be system prompt")
	}
}

func TestClear_EmptySession(t *testing.T) {
	ctx := newEmptyCtx()
	result, _ := commands.Dispatch(ctx, "/clear")
	if result.Action != commands.ActionClearHistory {
		t.Fatalf("expected ActionClearHistory")
	}
	if len(result.Messages) != 0 {
		t.Errorf("expected empty Result.Messages, got %d", len(result.Messages))
	}
}

func TestHistory(t *testing.T) {
	ctx := newCtx()
	result, _ := commands.Dispatch(ctx, "/history")
	if !strings.Contains(result.Output, "Hello") || !strings.Contains(result.Output, "Hi there!") {
		t.Errorf("history missing messages: %q", result.Output)
	}
}

func TestExport(t *testing.T) {
	ctx := newCtx()
	result, _ := commands.Dispatch(ctx, "/export")
	if !strings.Contains(result.Output, `"id":"test"`) {
		t.Errorf("export output unexpected: %q", result.Output)
	}
}

func TestInfo(t *testing.T) {
	ctx := newCtx()
	result, _ := commands.Dispatch(ctx, "/info")
	if !strings.Contains(result.Output, "ollama") || !strings.Contains(result.Output, "llama3.2:1b") {
		t.Errorf("info output missing fields: %q", result.Output)
	}
}

func TestInfo_ShowsTitle(t *testing.T) {
	ctx := newCtx()
	ctx.Session.Title = "My Session"
	result, _ := commands.Dispatch(ctx, "/info")
	if !strings.Contains(result.Output, "My Session") {
		t.Errorf("info output missing title: %q", result.Output)
	}
}

func TestCaseInsensitiveCommand(t *testing.T) {
	ctx := newCtx()
	result, isCmd := commands.Dispatch(ctx, "/HELP")
	if !isCmd {
		t.Fatal("HELP not recognised")
	}
	if !strings.Contains(result.Output, "/model") {
		t.Errorf("help output from uppercase command: %q", result.Output)
	}
}

func TestSystem_ShowEmptySession(t *testing.T) {
	ctx := newEmptyCtx()
	result, isCmd := commands.Dispatch(ctx, "/system")
	if !isCmd {
		t.Fatal("not recognised as command")
	}
	if !strings.Contains(result.Output, "no system prompt") {
		t.Errorf("expected 'no system prompt' message, got: %q", result.Output)
	}
}

func TestSystem_SetEmptySession(t *testing.T) {
	ctx := newEmptyCtx()
	result, isCmd := commands.Dispatch(ctx, "/system You are a pirate.")
	if !isCmd {
		t.Fatal("not recognised as command")
	}
	if result.Output == "" {
		t.Error("expected non-empty error output")
	}
	if len(ctx.Session.Messages) != 0 {
		t.Errorf("expected session to remain empty, got %d messages", len(ctx.Session.Messages))
	}
}
