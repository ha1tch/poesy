// Package ollama provides a typed client for the Ollama REST API.
package ollama

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/ha1tch/poesy/internal/chat"
	"github.com/ha1tch/poesy/internal/model"
)

// --- Error types -----------------------------------------------------------

// ErrConnection is returned when the Ollama server cannot be reached.
type ErrConnection struct{ Cause error }

func (e ErrConnection) Error() string { return "ollama: connection failed: " + e.Cause.Error() }
func (e ErrConnection) Unwrap() error { return e.Cause }

// ErrModelNotFound is returned when the requested model does not exist.
type ErrModelNotFound struct{ Model string }

func (e ErrModelNotFound) Error() string { return fmt.Sprintf("ollama: model %q not found", e.Model) }

// ErrContextExceeded is returned when the prompt exceeds the model's context window.
type ErrContextExceeded struct{ Model string }

func (e ErrContextExceeded) Error() string {
	return fmt.Sprintf("ollama: context window exceeded for model %q", e.Model)
}

// ErrAPI wraps unexpected API responses.
type ErrAPI struct {
	StatusCode int
	Body       string
}

func (e ErrAPI) Error() string {
	return fmt.Sprintf("ollama: API error %d: %s", e.StatusCode, e.Body)
}

// --- Client ----------------------------------------------------------------

const (
	DefaultBaseURL        = "http://localhost:11434"
	DefaultRequestTimeout = 120 * time.Second
	DefaultInfoTimeout    = 10 * time.Second
)

// Client communicates with a running Ollama instance.
type Client struct {
	baseURL    string
	model      string
	http       *http.Client
	streamHTTP *http.Client // no read deadline; used for streaming responses
}

// Option is a functional option for Client.
type Option func(*Client)

// WithBaseURL overrides the default Ollama base URL.
func WithBaseURL(url string) Option { return func(c *Client) { c.baseURL = url } }

// WithRequestTimeout overrides the per-request HTTP timeout.
func WithRequestTimeout(d time.Duration) Option {
	return func(c *Client) { c.http = &http.Client{Timeout: d} }
}

// New creates a Client for the given model with optional overrides.
func New(model string, opts ...Option) *Client {
	c := &Client{
		baseURL:    DefaultBaseURL,
		model:      model,
		http:       &http.Client{Timeout: DefaultRequestTimeout},
		streamHTTP: &http.Client{},
	}
	for _, o := range opts {
		o(c)
	}
	return c
}

// ModelInfo holds information returned by the /api/show endpoint.
type ModelInfo struct {
	ContextLength int
}

// GetModelInfo queries model metadata. Returns a typed error if the
// server is unreachable or the model is not found.
func (c *Client) GetModelInfo(ctx context.Context) (ModelInfo, error) {
	body, _ := json.Marshal(map[string]string{"name": c.model})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/api/show", bytes.NewReader(body))
	if err != nil {
		return ModelInfo{}, ErrConnection{Cause: err}
	}
	req.Header.Set("Content-Type", "application/json")

	infoClient := &http.Client{Timeout: DefaultInfoTimeout}
	resp, err := infoClient.Do(req)
	if err != nil {
		return ModelInfo{}, ErrConnection{Cause: err}
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		return ModelInfo{}, ErrModelNotFound{Model: c.model}
	}
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return ModelInfo{}, ErrAPI{StatusCode: resp.StatusCode, Body: string(b)}
	}

	var raw struct {
		ModelInfo map[string]any `json:"model_info"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&raw); err != nil {
		return ModelInfo{}, fmt.Errorf("ollama: failed to decode model info: %w", err)
	}

	mi := ModelInfo{}
	if v, ok := raw.ModelInfo["llama.context_length"]; ok {
		switch n := v.(type) {
		case float64:
			mi.ContextLength = int(n)
		}
	}
	return mi, nil
}

// chatRequest is the wire format for /api/chat.
type chatRequest struct {
	Model      string            `json:"model"`
	Messages   []chat.APIMessage `json:"messages"`
	Stream     bool              `json:"stream"`
	NumPredict int               `json:"num_predict,omitempty"` // max tokens; 0 = model default
}

// chatResponse is used for both streaming and non-streaming /api/chat responses.
type chatResponse struct {
	Message chat.APIMessage `json:"message"`
	Error   string          `json:"error,omitempty"`
	Done    bool            `json:"done"`
}

// streamChunk is a single NDJSON line from a streaming /api/chat response.
type streamChunk struct {
	Message struct {
		Content string `json:"content"`
	} `json:"message"`
	Error string `json:"error,omitempty"`
	Done  bool   `json:"done"`
}

// Chat sends a list of messages and returns the assistant's reply.
func (c *Client) Chat(ctx context.Context, messages []chat.APIMessage) (string, error) {
	return c.chatInternal(ctx, messages, 0)
}

// ChatWithOptions implements model.Provider with per-request overrides.
func (c *Client) ChatWithOptions(ctx context.Context, messages []chat.APIMessage, opts model.ChatOptions) (string, error) {
	return c.chatInternal(ctx, messages, opts.MaxTokens)
}

func (c *Client) chatInternal(ctx context.Context, messages []chat.APIMessage, maxTokens int) (string, error) {
	payload := chatRequest{
		Model:      c.model,
		Messages:   messages,
		Stream:     false,
		NumPredict: maxTokens,
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("ollama: failed to marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return "", ErrConnection{Cause: err}
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.http.Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return "", fmt.Errorf("ollama: request timed out after %s", c.http.Timeout)
		}
		return "", ErrConnection{Cause: err}
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		raw := string(b)
		if resp.StatusCode == http.StatusNotFound {
			return "", ErrModelNotFound{Model: c.model}
		}
		return "", ErrAPI{StatusCode: resp.StatusCode, Body: raw}
	}

	var result chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return "", fmt.Errorf("ollama: failed to decode response: %w", err)
	}

	// Ollama encodes context-exceeded as a non-empty error field on a 200.
	if result.Error != "" {
		if isContextError(result.Error) {
			return "", ErrContextExceeded{Model: c.model}
		}
		return "", ErrAPI{StatusCode: http.StatusOK, Body: result.Error}
	}

	return result.Message.Content, nil
}

// StreamChat sends messages and streams response tokens to cb.
// Ollama uses NDJSON: each line is a JSON object with a partial message.
func (c *Client) StreamChat(ctx context.Context, messages []chat.APIMessage, cb model.TokenCallback) (string, error) {
	payload := chatRequest{
		Model:    c.model,
		Messages: messages,
		Stream:   true,
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("ollama: failed to marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return "", ErrConnection{Cause: err}
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.streamHTTP.Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return "", fmt.Errorf("ollama: request timed out")
		}
		return "", ErrConnection{Cause: err}
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		if resp.StatusCode == http.StatusNotFound {
			return "", ErrModelNotFound{Model: c.model}
		}
		return "", ErrAPI{StatusCode: resp.StatusCode, Body: string(b)}
	}

	var sb strings.Builder
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			continue
		}

		var chunk streamChunk
		if err := json.Unmarshal([]byte(line), &chunk); err != nil {
			continue // skip malformed lines
		}

		if chunk.Error != "" {
			if isContextError(chunk.Error) {
				return "", ErrContextExceeded{Model: c.model}
			}
			return "", ErrAPI{StatusCode: http.StatusOK, Body: chunk.Error}
		}

		if tok := chunk.Message.Content; tok != "" {
			sb.WriteString(tok)
			if !cb(tok) {
				return sb.String(), nil // caller aborted
			}
		}

		if chunk.Done {
			break
		}
	}
	if err := scanner.Err(); err != nil {
		return sb.String(), fmt.Errorf("ollama: stream read error: %w", err)
	}

	return sb.String(), nil
}

// isContextError detects Ollama's context-exceeded error string.
func isContextError(s string) bool {
	return strings.Contains(s, "context length") || strings.Contains(s, "context window")
}
