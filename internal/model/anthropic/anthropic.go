// Package anthropic implements the model.Provider interface for Anthropic's
// Messages API (claude-* models).
//
// Required environment variable:
//
//	ANTHROPIC_API_KEY   — your Anthropic API key
//
// Optional environment variables:
//
//	ANTHROPIC_BASE_URL  — override the API base (default: https://api.anthropic.com)
package anthropic

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/ha1tch/poesy/internal/chat"
	"github.com/ha1tch/poesy/internal/model"
)

func init() {
	model.RegisterAnthropic(New)
}

const (
	defaultBaseURL = "https://api.anthropic.com"
	defaultModel   = "claude-haiku-4-5"
	apiVersion     = "2023-06-01"
	requestTimeout = 120 * time.Second
)

// Client sends requests to the Anthropic Messages API.
type Client struct {
	apiKey     string
	baseURL    string
	model      string
	http       *http.Client
	streamHTTP *http.Client // no read deadline; used for streaming responses
}

// New creates an Anthropic Client. If apiKey is empty it is read from
// ANTHROPIC_API_KEY. If model is empty the default model is used.
func New(model_, apiKey string) (model.Provider, error) {
	if apiKey == "" {
		apiKey = os.Getenv("ANTHROPIC_API_KEY")
	}
	if apiKey == "" {
		return nil, fmt.Errorf("anthropic: ANTHROPIC_API_KEY is not set")
	}
	baseURL := os.Getenv("ANTHROPIC_BASE_URL")
	if baseURL == "" {
		baseURL = defaultBaseURL
	}
	if model_ == "" {
		model_ = defaultModel
	}
	return &Client{
		apiKey:     apiKey,
		baseURL:    strings.TrimRight(baseURL, "/"),
		model:      model_,
		http:       &http.Client{Timeout: requestTimeout},
		streamHTTP: &http.Client{},
	}, nil
}

// Name implements model.Provider.
func (c *Client) Name() string { return "anthropic" }

// --- wire types ------------------------------------------------------------

type requestBody struct {
	Model     string    `json:"model"`
	MaxTokens int       `json:"max_tokens"`
	System    string    `json:"system,omitempty"`
	Messages  []wireMsg `json:"messages"`
	Stream    bool      `json:"stream,omitempty"`
}

type wireMsg struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type responseBody struct {
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
	Error *struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

// Chat implements model.Provider (non-streaming).
func (c *Client) Chat(ctx context.Context, messages []chat.APIMessage) (string, error) {
	return c.ChatWithOptions(ctx, messages, model.ChatOptions{})
}

// ChatWithOptions implements model.Provider with per-request overrides.
func (c *Client) ChatWithOptions(ctx context.Context, messages []chat.APIMessage, opts model.ChatOptions) (string, error) {
	system, wire := splitMessages(messages)

	maxTokens := 4096
	if opts.MaxTokens > 0 {
		maxTokens = opts.MaxTokens
	}

	body := requestBody{
		Model:     c.model,
		MaxTokens: maxTokens,
		System:    system,
		Messages:  wire,
	}

	data, err := json.Marshal(body)
	if err != nil {
		return "", fmt.Errorf("anthropic: marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/v1/messages", bytes.NewReader(data))
	if err != nil {
		return "", fmt.Errorf("anthropic: build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", c.apiKey)
	req.Header.Set("anthropic-version", apiVersion)

	resp, err := c.http.Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return "", fmt.Errorf("anthropic: request timed out")
		}
		return "", fmt.Errorf("anthropic: connection failed: %w", err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("anthropic: read response body: %w", err)
	}

	var result responseBody
	if err := json.Unmarshal(raw, &result); err != nil {
		return "", fmt.Errorf("anthropic: decode response: %w", err)
	}

	if result.Error != nil {
		return "", fmt.Errorf("anthropic: API error (%s): %s", result.Error.Type, result.Error.Message)
	}

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("anthropic: unexpected status %d: %s", resp.StatusCode, string(raw))
	}

	for _, block := range result.Content {
		if block.Type == "text" {
			return strings.TrimSpace(block.Text), nil
		}
	}
	return "", fmt.Errorf("anthropic: no text block in response")
}

// StreamChat implements model.Provider using Anthropic's SSE streaming.
// Events of type "content_block_delta" carry incremental text tokens.
func (c *Client) StreamChat(ctx context.Context, messages []chat.APIMessage, cb model.TokenCallback) (string, error) {
	system, wire := splitMessages(messages)

	body := requestBody{
		Model:     c.model,
		MaxTokens: 4096,
		System:    system,
		Messages:  wire,
		Stream:    true,
	}

	data, err := json.Marshal(body)
	if err != nil {
		return "", fmt.Errorf("anthropic: marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/v1/messages", bytes.NewReader(data))
	if err != nil {
		return "", fmt.Errorf("anthropic: build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", c.apiKey)
	req.Header.Set("anthropic-version", apiVersion)
	req.Header.Set("Accept", "text/event-stream")

	resp, err := c.streamHTTP.Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return "", fmt.Errorf("anthropic: request timed out")
		}
		return "", fmt.Errorf("anthropic: connection failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		var errResp responseBody
		if jsonErr := json.Unmarshal(raw, &errResp); jsonErr == nil && errResp.Error != nil {
			return "", fmt.Errorf("anthropic: API error (%s): %s", errResp.Error.Type, errResp.Error.Message)
		}
		return "", fmt.Errorf("anthropic: unexpected status %d: %s", resp.StatusCode, string(raw))
	}

	var sb strings.Builder
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()

		// SSE lines are either "event: <type>" or "data: <json>" or blank.
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := line[len("data: "):]
		if payload == "[DONE]" {
			break
		}

		// Parse the delta event.
		var event struct {
			Type  string `json:"type"`
			Delta struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"delta"`
			Error *struct {
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(payload), &event); err != nil {
			continue
		}

		if event.Error != nil {
			return sb.String(), fmt.Errorf("anthropic: stream error (%s): %s", event.Error.Type, event.Error.Message)
		}

		if event.Type == "content_block_delta" && event.Delta.Type == "text_delta" {
			tok := event.Delta.Text
			if tok != "" {
				sb.WriteString(tok)
				if !cb(tok) {
					return sb.String(), nil
				}
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return sb.String(), fmt.Errorf("anthropic: stream read error: %w", err)
	}

	return strings.TrimSpace(sb.String()), nil
}

// splitMessages separates the optional leading system message from the
// user/assistant turns. Anthropic's API requires the system prompt to be
// sent in a dedicated top-level field, not inside the messages array.
// Any additional system-role messages (e.g. injected summaries) are
// prepended to the next user message so no information is lost.
func splitMessages(msgs []chat.APIMessage) (system string, wire []wireMsg) {
	if len(msgs) == 0 {
		return "", nil
	}

	i := 0
	// Collect all leading/injected system messages into one block.
	var systemParts []string
	for i < len(msgs) && msgs[i].Role == "system" {
		systemParts = append(systemParts, msgs[i].Content)
		i++
	}
	system = strings.Join(systemParts, "\n\n")

	// Convert the remaining user/assistant turns.
	for ; i < len(msgs); i++ {
		m := msgs[i]
		role := m.Role
		// Anthropic only accepts "user" and "assistant".
		if role != "user" && role != "assistant" {
			role = "user"
		}
		wire = append(wire, wireMsg{Role: role, Content: m.Content})
	}
	return system, wire
}
