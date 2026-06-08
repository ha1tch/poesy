// Package vision provides image recognition via Ollama multimodal models.
package vision

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// SupportedExtensions lists the image formats accepted by Moondream via Ollama.
var SupportedExtensions = map[string]bool{
	".jpg":  true,
	".jpeg": true,
	".png":  true,
	".gif":  true,
	".webp": true,
	".bmp":  true,
}

// ErrUnsupportedFormat is returned when the file extension is not a recognised image type.
type ErrUnsupportedFormat struct{ Ext string }

func (e ErrUnsupportedFormat) Error() string {
	return fmt.Sprintf("vision: unsupported image format %q", e.Ext)
}

// ErrFileNotFound is returned when the image path does not exist.
type ErrFileNotFound struct{ Path string }

func (e ErrFileNotFound) Error() string {
	return fmt.Sprintf("vision: file not found: %s", e.Path)
}

// ImageInput is the result of parsing a # file: directive or an implicit path
// detected at the end of user input.
type ImageInput struct {
	// Path is the cleaned, absolute path to the image file.
	Path string

	// Question is the optional question the user asked about the image.
	// Empty if the user provided no question (triggers auto-description).
	Question string
}

// DefaultPrompt is used when the user provides no question.
const DefaultPrompt = "Describe this image in detail."

// Prompt returns the question to send to the vision model.
func (i ImageInput) Prompt() string {
	if strings.TrimSpace(i.Question) == "" {
		return DefaultPrompt
	}
	return i.Question
}

// ParseDirective attempts to parse a user input line as a "# file:" directive.
// Returns nil, nil if the line is not a file directive.
// Returns nil, err if the line is a directive but is malformed or unsupported.
//
// Path handling:
//   - Shell-style quoting is supported: paths may be wrapped in " or ' to
//     allow embedded spaces.
//   - A leading ~/ is expanded to the user's home directory.
//   - The resolved path is cleaned and made absolute.
//   - File existence is NOT checked here; that happens in Describe.
func ParseDirective(line string) (*ImageInput, error) {
	const prefix = "# file:"
	trimmed := strings.TrimSpace(line)
	if !strings.HasPrefix(trimmed, prefix) {
		return nil, nil
	}

	rest := strings.TrimSpace(trimmed[len(prefix):])
	if rest == "" {
		return nil, fmt.Errorf("vision: # file: directive requires a path")
	}

	path, question, err := splitPathAndQuestion(rest)
	if err != nil {
		return nil, err
	}

	path, err = resolvePath(path)
	if err != nil {
		return nil, err
	}

	ext := strings.ToLower(filepath.Ext(path))
	if !SupportedExtensions[ext] {
		return nil, ErrUnsupportedFormat{Ext: ext}
	}

	return &ImageInput{Path: path, Question: question}, nil
}

// DetectImplicitImage checks whether the last line of input looks like a local
// image file path that actually exists on disk. If so, it returns an ImageInput
// where the Question is everything before that final line, and the Path is the
// resolved file path.
//
// This allows users to type a question followed by a bare file path without
// needing the "# file:" markup:
//
//	What breed is this dog?
//	~/photos/rex.jpg
//
// Returns nil, nil when the last line is not a recognised existing image file.
// Returns nil, err only for resolution errors (e.g. invalid home directory).
func DetectImplicitImage(input string) (*ImageInput, error) {
	// Split into lines, ignoring trailing blank lines.
	lines := strings.Split(strings.TrimRight(input, "\n\r"), "\n")
	if len(lines) == 0 {
		return nil, nil
	}

	lastLine := strings.TrimSpace(lines[len(lines)-1])
	if lastLine == "" {
		return nil, nil
	}

	// Must look like a path: starts with /, ~/, ./, ../ or is a bare filename
	// with a supported image extension. We check the extension first (cheap)
	// before touching the filesystem.
	ext := strings.ToLower(filepath.Ext(lastLine))
	if !SupportedExtensions[ext] {
		return nil, nil
	}

	resolved, err := resolvePath(lastLine)
	if err != nil {
		return nil, err
	}

	// Only treat it as an image if the file actually exists.
	if _, statErr := os.Stat(resolved); statErr != nil {
		return nil, nil
	}

	// Everything before the last line is the question (may be empty).
	var question string
	if len(lines) > 1 {
		question = strings.TrimSpace(strings.Join(lines[:len(lines)-1], "\n"))
	}

	return &ImageInput{Path: resolved, Question: question}, nil
}

// splitPathAndQuestion extracts the path and optional question from the text
// that follows "# file:". It honours shell-style single and double quoting so
// that paths containing spaces can be expressed without escaping.
//
// Quoted form:   "/home/user/my photos/cat.jpg" what breed?
// Unquoted form: /home/user/photos/cat.jpg what breed?
//
// In the unquoted form the path ends at the first whitespace character.
func splitPathAndQuestion(s string) (path, question string, err error) {
	if len(s) == 0 {
		return "", "", fmt.Errorf("vision: empty path")
	}

	// Quoted path.
	if s[0] == '"' || s[0] == '\'' {
		quote := rune(s[0])
		end := strings.IndexRune(s[1:], quote)
		if end == -1 {
			return "", "", fmt.Errorf("vision: unterminated %c in path", quote)
		}
		path = s[1 : end+1]
		question = strings.TrimSpace(s[end+2:])
		return path, question, nil
	}

	// Unquoted path: split on first whitespace.
	parts := strings.SplitN(s, " ", 2)
	path = parts[0]
	if len(parts) == 2 {
		question = strings.TrimSpace(parts[1])
	}
	return path, question, nil
}

// resolvePath expands a leading ~/, cleans the path, and makes it absolute.
func resolvePath(path string) (string, error) {
	if path == "~" || path == "~/" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", fmt.Errorf("vision: cannot expand ~: %w", err)
		}
		return home, nil
	}
	if strings.HasPrefix(path, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", fmt.Errorf("vision: cannot expand ~: %w", err)
		}
		path = filepath.Join(home, path[2:])
	}

	// filepath.Abs also calls filepath.Clean internally.
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", fmt.Errorf("vision: cannot make path absolute: %w", err)
	}
	return abs, nil
}

// --- Ollama multimodal client ---------------------------------------------

const defaultVisionTimeout = 120 * time.Second

// Client sends images to an Ollama multimodal model.
type Client struct {
	baseURL string
	model   string
	http    *http.Client
}

// NewClient creates a vision Client.
func NewClient(baseURL, model string) *Client {
	return &Client{
		baseURL: baseURL,
		model:   model,
		http:    &http.Client{Timeout: defaultVisionTimeout},
	}
}

// visionRequest is the Ollama /api/generate wire format for multimodal input.
// We use /api/generate (not /api/chat) because Moondream's image support
// is exposed through the generate endpoint in Ollama.
type visionRequest struct {
	Model  string   `json:"model"`
	Prompt string   `json:"prompt"`
	Images []string `json:"images"` // base64-encoded, no data URI prefix
	Stream bool     `json:"stream"`
}

type visionResponse struct {
	Response string `json:"response"`
	Error    string `json:"error,omitempty"`
}

// Describe loads the image at img.Path, sends it to the vision model with
// img.Prompt(), and returns the model's response.
func (c *Client) Describe(ctx context.Context, img ImageInput) (string, error) {
	b64, err := loadImageBase64(img.Path)
	if err != nil {
		return "", err
	}

	payload := visionRequest{
		Model:  c.model,
		Prompt: img.Prompt(),
		Images: []string{b64},
		Stream: false,
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("vision: marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/api/generate", bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("vision: build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.http.Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return "", fmt.Errorf("vision: request timed out")
		}
		return "", fmt.Errorf("vision: connection failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		return "", fmt.Errorf("vision: model %q not found in Ollama — run: ollama pull %s", c.model, c.model)
	}
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("vision: API error %d: %s", resp.StatusCode, string(b))
	}

	var result visionResponse
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return "", fmt.Errorf("vision: decode response: %w", err)
	}
	if result.Error != "" {
		return "", fmt.Errorf("vision: model error: %s", result.Error)
	}

	return strings.TrimSpace(result.Response), nil
}

// loadImageBase64 reads a file from disk and returns its base64 encoding.
// Uses a single os.ReadFile call; the ErrNotExist case is mapped to the
// typed ErrFileNotFound to preserve the original error contract.
func loadImageBase64(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", ErrFileNotFound{Path: path}
		}
		return "", fmt.Errorf("vision: read file %s: %w", path, err)
	}
	return base64.StdEncoding.EncodeToString(data), nil
}
