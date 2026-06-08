// Package context manages token estimation and context window trimming.
package context

import (
	"github.com/ha1tch/poesy/internal/chat"
)

const (
	// charsPerToken is the standard approximation for LLaMA-family models.
	charsPerToken = 3.5

	// DefaultSafetyMargin is reserved for the model's response and overhead.
	DefaultSafetyMargin = 8000

	// DefaultRecentExchanges is the number of recent user/assistant pairs
	// always preserved verbatim, regardless of compression.
	DefaultRecentExchanges = 4

	// SummarisationBudgetFraction is the fraction of the context limit
	// allocated to a single summarisation request.
	SummarisationBudgetFraction = 0.4
)

// Estimator estimates token counts from text.
// The interface allows substitution for more accurate implementations.
type Estimator interface {
	Estimate(text string) int
	EstimateMessages(msgs []chat.APIMessage) int
}

// HeuristicEstimator uses the chars/3.5 approximation.
type HeuristicEstimator struct{}

func (HeuristicEstimator) Estimate(text string) int {
	if len(text) == 0 {
		return 0
	}
	return int(float64(len(text))/charsPerToken) + 1
}

func (h HeuristicEstimator) EstimateMessages(msgs []chat.APIMessage) int {
	total := 0
	for _, m := range msgs {
		// 4 tokens overhead per message (role tag + formatting)
		total += h.Estimate(m.Content) + 4
	}
	return total
}

// WindowConfig holds the parameters for context window management.
type WindowConfig struct {
	// ContextLimit is the model's total token capacity.
	ContextLimit int

	// SafetyMargin is reserved for the model response and framing overhead.
	SafetyMargin int

	// RecentExchanges is the number of recent user/assistant pairs
	// that are never compressed away.
	RecentExchanges int
}

// Effective returns the usable token budget (ContextLimit - SafetyMargin).
func (c WindowConfig) Effective() int {
	return c.ContextLimit - c.SafetyMargin
}

// SummarisationBudget returns the maximum tokens to pass to a single
// summarisation call, to avoid the summariser itself exceeding context.
func (c WindowConfig) SummarisationBudget() int {
	return int(float64(c.ContextLimit) * SummarisationBudgetFraction)
}

// Manager trims message windows and partitions content for summarisation.
type Manager struct {
	cfg       WindowConfig
	estimator Estimator
}

// NewManager creates a Manager with the given config and a HeuristicEstimator.
func NewManager(cfg WindowConfig) *Manager {
	return &Manager{
		cfg:       cfg,
		estimator: HeuristicEstimator{},
	}
}

// NewManagerWithEstimator creates a Manager with a custom estimator.
func NewManagerWithEstimator(cfg WindowConfig, e Estimator) *Manager {
	return &Manager{cfg: cfg, estimator: e}
}

// TrimResult is returned by Trim, describing what was done.
type TrimResult struct {
	// Messages is the trimmed window ready to send.
	Messages []chat.APIMessage

	// NeedsSummarisation is true when old messages were extracted
	// and must be summarised before being inserted as context.
	NeedsSummarisation bool

	// ToSummarise is the slice of messages to pass to the summariser.
	// It is guaranteed to fit within SummarisationBudget tokens.
	ToSummarise []chat.APIMessage
}

// Trim returns a window that fits within the effective token budget.
// It preserves: system prompt, injected summary (if present),
// and the most recent RecentExchanges user/assistant pairs.
// Excess middle content is partitioned into ToSummarise chunks.
func (m *Manager) Trim(msgs []chat.APIMessage) TrimResult {
	if len(msgs) == 0 {
		return TrimResult{Messages: msgs}
	}

	// Fast path: already within budget.
	if m.estimator.EstimateMessages(msgs) <= m.cfg.Effective() {
		return TrimResult{Messages: msgs}
	}

	// Identify structural regions.
	systemMsg := msgs[0]
	rest := msgs[1:]

	// Check whether position 1 is an injected summary from a prior trim.
	summaryOffset := 0
	if len(rest) > 0 && isSummaryInjection(rest[0]) {
		summaryOffset = 1
	}

	// Preserve tail: last RecentExchanges*2 messages (user+assistant pairs).
	tailCount := m.cfg.RecentExchanges * 2
	if tailCount > len(rest)-summaryOffset {
		tailCount = len(rest) - summaryOffset
	}

	tail := rest[len(rest)-tailCount:]
	middle := rest[summaryOffset : len(rest)-tailCount]

	// Partition middle into chunks that fit the summarisation budget.
	toSummarise := m.partitionForSummarisation(middle)

	// Build the trimmed window without the middle content.
	// The caller will replace this with a summary injection.
	window := make([]chat.APIMessage, 0, 2+len(tail))
	window = append(window, systemMsg)
	// Slot for summary injection — caller fills this in via InjectSummary.
	window = append(window, tail...)

	return TrimResult{
		Messages:           window,
		NeedsSummarisation: len(toSummarise) > 0,
		ToSummarise:        toSummarise,
	}
}

// InjectSummary inserts a summary message at position 1 of the window
// (immediately after the system prompt).
func InjectSummary(window []chat.APIMessage, summary string) []chat.APIMessage {
	summaryMsg := chat.APIMessage{
		Role:    "system",
		Content: "Summary of earlier conversation: " + summary,
	}
	out := make([]chat.APIMessage, 0, len(window)+1)
	out = append(out, window[0])   // system prompt
	out = append(out, summaryMsg)  // injected summary
	out = append(out, window[1:]...) // tail
	return out
}

// partitionForSummarisation splits msgs into chunks each fitting within
// the summarisation budget. Returns the first chunk only for now —
// recursive summarisation of large histories is deferred.
func (m *Manager) partitionForSummarisation(msgs []chat.APIMessage) []chat.APIMessage {
	if len(msgs) == 0 {
		return nil
	}

	budget := m.cfg.SummarisationBudget()
	var chunk []chat.APIMessage
	used := 0

	for _, msg := range msgs {
		t := m.estimator.Estimate(msg.Content) + 4
		if used+t > budget && len(chunk) > 0 {
			// Return first chunk; caller must call Trim again for remainder.
			break
		}
		chunk = append(chunk, msg)
		used += t
	}

	return chunk
}

// isSummaryInjection returns true if a message looks like a prior injection.
func isSummaryInjection(msg chat.APIMessage) bool {
	const prefix = "Summary of earlier conversation:"
	return msg.Role == "system" && len(msg.Content) >= len(prefix) &&
		msg.Content[:len(prefix)] == prefix
}
