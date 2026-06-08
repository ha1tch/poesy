// Package model defines the Provider interface that every remote LLM backend
// must satisfy, plus the shared request/response types that flow through it.
//
// Adding a new provider means implementing Provider and registering it in
// NewProvider — main.go never needs to import the concrete package directly.
package model

import (
	"context"
	"fmt"

	"github.com/ha1tch/poesy/internal/chat"
)

// TokenCallback is called for each streamed token. Return false to abort.
type TokenCallback func(token string) bool

// ChatOptions carries optional per-request overrides.
// Zero values mean "use the provider default".
type ChatOptions struct {
	// MaxTokens caps the response length. 0 means use the provider default.
	MaxTokens int
}

// Provider is the single interface every remote model backend must satisfy.
type Provider interface {
	Chat(ctx context.Context, messages []chat.APIMessage) (string, error)
	ChatWithOptions(ctx context.Context, messages []chat.APIMessage, opts ChatOptions) (string, error)
	StreamChat(ctx context.Context, messages []chat.APIMessage, cb TokenCallback) (string, error)
	Name() string
}

// Config holds the provider-independent settings resolved from the environment.
// Provider-specific settings (API keys, base URLs) are read inside each
// sub-package from their own env vars.
type Config struct {
	// ProviderName selects which backend to use.
	// Accepted values: "ollama" (default), "anthropic", "openai".
	ProviderName string

	// Model is the provider-specific model identifier.
	// When empty each provider falls back to a sensible default.
	Model string
}

// NewProvider constructs the named provider.  It returns an error if the name
// is unknown or if mandatory configuration (e.g. an API key) is missing.
//
// Callers pass apiKey as an empty string when the provider reads it from its
// own environment variable; this parameter is here so tests can inject keys
// without touching os.Setenv.
func NewProvider(name, model, apiKey string) (Provider, error) {
	switch name {
	case "ollama", "":
		// Import-cycle-free: main already imports ollama directly.
		// Return a sentinel so the caller knows to use its existing client.
		return nil, ErrUseOllama
	case "anthropic":
		// Lazily imported via the sub-package to keep the graph acyclic.
		return newAnthropic(model, apiKey)
	case "openai":
		return newOpenAI(model, apiKey)
	default:
		return nil, fmt.Errorf("model: unknown provider %q (want ollama|anthropic|openai)", name)
	}
}

// ErrUseOllama is returned by NewProvider when the caller selects "ollama".
// main.go treats this as a signal to use its existing ollama.Client, keeping
// that package's richer error types (ErrConnection, ErrContextExceeded, …)
// available without wrapping them.
var ErrUseOllama = fmt.Errorf("model: use ollama client directly")

// --- constructor hooks (filled in by sub-packages) -------------------------
// These are package-level vars so that the sub-packages can set them with an
// init() function, avoiding import cycles while still allowing NewProvider to
// remain the single dispatch point.

var newAnthropic func(model, apiKey string) (Provider, error)
var newOpenAI func(model, apiKey string) (Provider, error)

// RegisterAnthropic is called by the anthropic sub-package's init() to wire
// itself into NewProvider without creating an import cycle.
func RegisterAnthropic(fn func(model, apiKey string) (Provider, error)) {
	newAnthropic = fn
}

// RegisterOpenAI is called by the openai sub-package's init() to wire
// itself into NewProvider without creating an import cycle.
func RegisterOpenAI(fn func(model, apiKey string) (Provider, error)) {
	newOpenAI = fn
}
