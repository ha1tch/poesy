// Package commands implements slash-command parsing and dispatch for the
// poesy REPL. Commands begin with "/" and are handled before the input
// is sent to the LLM.
//
// Available commands:
//
//	/help                    — list all commands
//	/model [name]            — show or change the active model
//	/system [prompt]         — show or replace the system prompt
//	/title [title]           — show or set the session title (locks auto-title)
//	/clear                   — clear history (keep system prompt)
//	/history                 — print the conversation so far
//	/export                  — print session JSON to stdout
//	/info                    — show session info (name, message count, provider)
package commands

import (
	"fmt"
	"strings"

	chatpkg "github.com/ha1tch/poesy/internal/chat"
)

// Action is returned by a command handler to tell the REPL what to do next.
type Action int

const (
	// ActionNone means the command ran and the REPL should prompt again.
	ActionNone Action = iota

	// ActionModelChanged means the active model string was updated.
	ActionModelChanged

	// ActionClearHistory means the session history was wiped.
	ActionClearHistory

	// ActionTitleChanged means the session title was updated.
	// The REPL should persist the new title to the store.
	ActionTitleChanged

	// ActionQuit means the user asked to quit.
	ActionQuit
)

// Result is the output of a command handler.
type Result struct {
	Action   Action
	NewModel string           // filled when Action == ActionModelChanged
	NewTitle string           // filled when Action == ActionTitleChanged
	Messages []chatpkg.Message // filled when Action == ActionClearHistory
	Output   string           // informational text to print (may be empty)
}

// Context carries all mutable state that commands may need to read or modify.
type Context struct {
	SessionName  string
	ProviderName string
	ModelName    string
	Session      *chatpkg.Session
	ExportJSON   func() ([]byte, error)
}

// Handler processes a slash command.
type Handler func(ctx *Context, args string) Result

// registry maps the bare command name (without "/") to its handler.
var registry = map[string]Handler{
	"help":    cmdHelp,
	"model":   cmdModel,
	"system":  cmdSystem,
	"title":   cmdTitle,
	"clear":   cmdClear,
	"history": cmdHistory,
	"export":  cmdExport,
	"info":    cmdInfo,
}

// Dispatch parses and executes a slash command. It returns (result, true) if
// the input was a slash command, or (Result{}, false) if it was not.
func Dispatch(ctx *Context, input string) (Result, bool) {
	if !strings.HasPrefix(input, "/") {
		return Result{}, false
	}

	rest := input[1:]
	name, args, _ := strings.Cut(rest, " ")
	name = strings.ToLower(strings.TrimSpace(name))
	args = strings.TrimSpace(args)

	h, ok := registry[name]
	if !ok {
		return Result{
			Output: fmt.Sprintf("Unknown command /%s — type /help for a list.", name),
		}, true
	}

	return h(ctx, args), true
}

// --- handlers --------------------------------------------------------------

func cmdHelp(_ *Context, _ string) Result {
	return Result{Output: strings.TrimSpace(`
Available commands:
  /help              Show this help
  /model [name]      Show active model, or switch to a new one
  /system [prompt]   Show system prompt, or replace it
  /title [title]     Show session title, or set it (disables auto-title)
  /clear             Clear history (keeps system prompt and session name)
  /history           Print the conversation so far
  /export            Print session JSON to stdout
  /info              Show session name, provider, model, message count
`)}
}

func cmdModel(ctx *Context, args string) Result {
	if args == "" {
		return Result{Output: fmt.Sprintf("Active model: %s (provider: %s)", ctx.ModelName, ctx.ProviderName)}
	}
	old := ctx.ModelName
	ctx.ModelName = args
	return Result{
		Action:   ActionModelChanged,
		NewModel: args,
		Output:   fmt.Sprintf("Model changed: %s → %s (restart required for Ollama context limit)", old, args),
	}
}

func cmdSystem(ctx *Context, args string) Result {
	if len(ctx.Session.Messages) == 0 {
		if args == "" {
			return Result{Output: "(no system prompt)"}
		}
		return Result{Output: "Cannot set system prompt: session has no messages. This should not happen — please report it."}
	}

	if args == "" {
		current := ctx.Session.Messages[0].Content
		return Result{Output: fmt.Sprintf("System prompt:\n%s", current)}
	}

	ctx.Session.Messages[0] = chatpkg.Message{
		Role:    chatpkg.RoleSystem,
		Content: args,
		SentAt:  ctx.Session.Messages[0].SentAt,
	}
	return Result{Output: "System prompt updated. Takes effect on the next message."}
}

func cmdTitle(ctx *Context, args string) Result {
	if args == "" {
		title := ctx.Session.DisplayTitle()
		locked := ""
		if ctx.Session.TitleLocked {
			locked = " (manually set)"
		}
		return Result{Output: fmt.Sprintf("Session title: %s%s", title, locked)}
	}

	clean, errMsg := chatpkg.SanitiseTitle(args)
	if errMsg != "" {
		return Result{Output: "Title error: " + errMsg}
	}

	ctx.Session.Title = clean
	ctx.Session.TitleLocked = true
	return Result{
		Action:   ActionTitleChanged,
		NewTitle: clean,
		Output:   fmt.Sprintf("Title set to: %s", clean),
	}
}

func cmdClear(ctx *Context, _ string) Result {
	var kept []chatpkg.Message
	if len(ctx.Session.Messages) > 0 {
		kept = ctx.Session.Messages[:1]
	}
	ctx.Session.Messages = kept
	ctx.Session.UpdatedAt = ctx.Session.CreatedAt
	return Result{
		Action:   ActionClearHistory,
		Messages: kept,
		Output:   "History cleared. System prompt preserved.",
	}
}

func cmdHistory(ctx *Context, _ string) Result {
	if len(ctx.Session.Messages) == 0 {
		return Result{Output: "(empty)"}
	}

	var sb strings.Builder
	for i, m := range ctx.Session.Messages {
		if i > 0 {
			sb.WriteString("\n")
		}
		role := strings.ToUpper(string(m.Role))
		sb.WriteString(fmt.Sprintf("[%s] %s", role, m.Content))
	}
	return Result{Output: sb.String()}
}

func cmdExport(ctx *Context, _ string) Result {
	if ctx.ExportJSON == nil {
		return Result{Output: "Export not available."}
	}
	data, err := ctx.ExportJSON()
	if err != nil {
		return Result{Output: fmt.Sprintf("Export failed: %s", err)}
	}
	return Result{Output: string(data)}
}

func cmdInfo(ctx *Context, _ string) Result {
	msgCount := len(ctx.Session.Messages)
	userMsgs := msgCount
	if msgCount > 0 {
		userMsgs = msgCount - 1
	}
	title := ctx.Session.DisplayTitle()
	locked := ""
	if ctx.Session.TitleLocked {
		locked = " (locked)"
	}
	return Result{Output: fmt.Sprintf(
		"Session:  %s\nTitle:    %s%s\nProvider: %s\nModel:    %s\nMessages: %d (+ system prompt)",
		ctx.SessionName, title, locked, ctx.ProviderName, ctx.ModelName, userMsgs,
	)}
}
