// Package chat defines the core data model for sessions and messages.
package chat

import (
	"strings"
	"time"
	"unicode"
)

// Role represents the sender of a message.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
)

// MaxTitleLen is the maximum number of runes allowed in a session title.
const MaxTitleLen = 80

// SanitiseTitle trims whitespace, collapses interior runs of whitespace to a
// single space, strips non-printable characters, and truncates to MaxTitleLen
// runes. Returns an error string (not a Go error) so callers can surface it as
// user-facing output without wrapping.
func SanitiseTitle(s string) (string, string) {
	// Strip non-printable runes (but keep ordinary spaces).
	var b strings.Builder
	for _, r := range s {
		if r == '\t' || r == '\n' || r == '\r' {
			b.WriteRune(' ')
		} else if unicode.IsPrint(r) {
			b.WriteRune(r)
		}
	}
	s = b.String()

	// Collapse interior whitespace runs.
	fields := strings.Fields(s)
	s = strings.Join(fields, " ")

	if s == "" {
		return "", "title must not be empty"
	}

	// Truncate to MaxTitleLen runes.
	runes := []rune(s)
	if len(runes) > MaxTitleLen {
		runes = runes[:MaxTitleLen]
		s = strings.TrimRight(string(runes), " ")
	}

	return s, ""
}

// Message is a single turn in a conversation.
// SentAt is local metadata — it is never sent to the model.
type Message struct {
	Role    Role      `json:"role"`
	Content string    `json:"content"`
	SentAt  time.Time `json:"sent_at"`
}

// APIMessage is the wire format sent to Ollama.
// It contains only the fields the API accepts.
type APIMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ToAPI converts a Message to its API-safe representation.
func (m Message) ToAPI() APIMessage {
	return APIMessage{
		Role:    string(m.Role),
		Content: m.Content,
	}
}

// Session is a named conversation thread.
//
// Title is the human-readable display name shown in the session list.
// It may differ from ID, which is the immutable storage key.
//
// TitleLocked is true once the user (or a CLI subcommand) has set a title
// explicitly. When locked, automatic background title generation is skipped.
type Session struct {
	ID          string    `json:"id"`
	Title       string    `json:"title"`
	TitleLocked bool      `json:"title_locked"`
	CreatedAt   time.Time `json:"created_at"`
	UpdatedAt   time.Time `json:"updated_at"`
	Messages    []Message `json:"messages"`
}

// DisplayTitle returns the title if set, otherwise the ID.
func (s *Session) DisplayTitle() string {
	if s.Title != "" {
		return s.Title
	}
	return s.ID
}

// NewSession creates a session with the default system prompt.
func NewSession(id, systemPrompt string) *Session {
	now := time.Now().UTC()
	return &Session{
		ID:        id,
		CreatedAt: now,
		UpdatedAt: now,
		Messages: []Message{
			{
				Role:    RoleSystem,
				Content: systemPrompt,
				SentAt:  now,
			},
		},
	}
}

// AddMessage appends a message and updates UpdatedAt.
func (s *Session) AddMessage(role Role, content string) {
	s.Messages = append(s.Messages, Message{
		Role:    role,
		Content: content,
		SentAt:  time.Now().UTC(),
	})
	s.UpdatedAt = time.Now().UTC()
}

// APIMessages returns the full message history in wire format.
func (s *Session) APIMessages() []APIMessage {
	out := make([]APIMessage, len(s.Messages))
	for i, m := range s.Messages {
		out[i] = m.ToAPI()
	}
	return out
}

// SessionMeta is a lightweight summary stored in the session index.
// It avoids loading full message history just to list sessions.
type SessionMeta struct {
	ID          string    `json:"id"`
	Title       string    `json:"title"`
	TitleLocked bool      `json:"title_locked"`
	CreatedAt   time.Time `json:"created_at"`
	UpdatedAt   time.Time `json:"updated_at"`
	MsgCount    int       `json:"msg_count"`
}

// DisplayTitle returns the title if set, otherwise the ID.
func (m *SessionMeta) DisplayTitle() string {
	if m.Title != "" {
		return m.Title
	}
	return m.ID
}
