// Package openai implements the model.Provider interface for OpenAI's
// Chat Completions API (gpt-* and o* models).
//
// Required environment variable:
//
//	OPENAI_API_KEY    — your OpenAI API key
//
// Optional environment variables:
//
//	OPENAI_BASE_URL   — override the API base, e.g. for Azure or a local proxy
//	                    (default: https://api.openai.com)
package openai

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
	model.RegisterOpenAI(New)
}

const (
	defaultBaseURL = "https://api.openai.com"
	defaultModel   = "gpt-4o-mini"
	requestTimeout = 120 * time.Second
)

// Client sends requests to the OpenAI Chat Completions API.
type Client struct {
	apiKey     string
	baseURL    string
	model      string
	http       *http.Client
	streamHTTP *http.Client // no read deadline; used for streaming responses
}

// New creates an OpenAI Client. If apiKey is empty it is read from
// OPENAI_API_KEY. If model is empty the default model is used.
func New(model_, apiKey string) (model.Provider, error) {
	if apiKey == "" {
		apiKey = os.Getenv("OPENAI_API_KEY")
	}
	if apiKey == "" {
		return nil, fmt.Errorf("openai: OPENAI_API_KEY is not set")
	}
	baseURL := os.Getenv("OPENAI_BASE_URL")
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
func (c *Client) Name() string { return "openai" }

// --- wire types ------------------------------------------------------------

type requestBody struct {
	Model     string    `json:"model"`
	Messages  []wireMsg `json:"messages"`
	MaxTokens int       `json:"max_tokens,omitempty"`
	Stream    bool      `json:"stream,omitempty"`
}

type wireMsg struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type responseBody struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    any    `json:"code"`
	} `json:"error"`
}

// Chat implements model.Provider (non-streaming).
func (c *Client) Chat(ctx context.Context, messages []chat.APIMessage) (string, error) {
	return c.ChatWithOptions(ctx, messages, model.ChatOptions{})
}

// ChatWithOptions implements model.Provider with per-request overrides.
func (c *Client) ChatWithOptions(ctx context.Context, messages []chat.APIMessage, opts model.ChatOptions) (string, error) {
	wire := make([]wireMsg, len(messages))
	for i, m := range messages {
		wire[i] = wireMsg{Role: m.Role, Content: m.Content}
	}

	body := requestBody{
		Model:     c.model,
		Messages:  wire,
		MaxTokens: opts.MaxTokens,
	}

	data, err := json.Marshal(body)
	if err != nil {
		return "", fmt.Errorf("openai: marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/v1/chat/completions", bytes.NewReader(data))
	if err != nil {
		return "", fmt.Errorf("openai: build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.apiKey)

	resp, err := c.http.Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return "", fmt.Errorf("openai: request timed out")
		}
		return "", fmt.Errorf("openai: connection failed: %w", err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("openai: read response body: %w", err)
	}

	var result responseBody
	if err := json.Unmarshal(raw, &result); err != nil {
		return "", fmt.Errorf("openai: decode response: %w", err)
	}

	if result.Error != nil {
		return "", fmt.Errorf("openai: API error (%s): %s", result.Error.Type, result.Error.Message)
	}

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("openai: unexpected status %d: %s", resp.StatusCode, string(raw))
	}

	if len(result.Choices) == 0 {
		return "", fmt.Errorf("openai: empty choices in response")
	}
	return strings.TrimSpace(result.Choices[0].Message.Content), nil
}

// StreamChat implements model.Provider using OpenAI's SSE streaming.
// OpenAI SSE uses "data: <json>" lines with delta content, terminated by "data: [DONE]".
func (c *Client) StreamChat(ctx context.Context, messages []chat.APIMessage, cb model.TokenCallback) (string, error) {
	wire := make([]wireMsg, len(messages))
	for i, m := range messages {
		wire[i] = wireMsg{Role: m.Role, Content: m.Content}
	}

	body := requestBody{
		Model:    c.model,
		Messages: wire,
		Stream:   true,
	}

	data, err := json.Marshal(body)
	if err != nil {
		return "", fmt.Errorf("openai: marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/v1/chat/completions", bytes.NewReader(data))
	if err != nil {
		return "", fmt.Errorf("openai: build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.apiKey)
	req.Header.Set("Accept", "text/event-stream")

	resp, err := c.streamHTTP.Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return "", fmt.Errorf("openai: request timed out")
		}
		return "", fmt.Errorf("openai: connection failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		var errResp responseBody
		if jsonErr := json.Unmarshal(raw, &errResp); jsonErr == nil && errResp.Error != nil {
			return "", fmt.Errorf("openai: API error (%s): %s", errResp.Error.Type, errResp.Error.Message)
		}
		return "", fmt.Errorf("openai: unexpected status %d: %s", resp.StatusCode, string(raw))
	}

	var sb strings.Builder
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()

		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := line[len("data: "):]
		if payload == "[DONE]" {
			break
		}

		var event struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
			Error *struct {
				Message string `json:"message"`
				Type    string `json:"type"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(payload), &event); err != nil {
			continue
		}

		if event.Error != nil {
			return sb.String(), fmt.Errorf("openai: stream error (%s): %s", event.Error.Type, event.Error.Message)
		}

		if len(event.Choices) > 0 {
			tok := event.Choices[0].Delta.Content
			if tok != "" {
				sb.WriteString(tok)
				if !cb(tok) {
					return sb.String(), nil
				}
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return sb.String(), fmt.Errorf("openai: stream read error: %w", err)
	}

	return strings.TrimSpace(sb.String()), nil
}
