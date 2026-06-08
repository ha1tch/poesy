package sessions_test

import (
	"strings"
	"testing"
	"time"

	"github.com/ha1tch/poesy/internal/chat"
	"github.com/ha1tch/poesy/internal/sessions"
)

func makeMetas(ids ...string) []chat.SessionMeta {
	now := time.Now()
	metas := make([]chat.SessionMeta, len(ids))
	for i, id := range ids {
		metas[i] = chat.SessionMeta{ID: id, UpdatedAt: now}
	}
	return metas
}

func TestPickByOrdinal_ValidNumber(t *testing.T) {
	metas := makeMetas("alpha", "beta", "gamma")
	got := sessions.PickByOrdinal("2", metas)
	if got != "beta" {
		t.Errorf("expected 'beta', got %q", got)
	}
}

func TestPickByOrdinal_OutOfRange(t *testing.T) {
	metas := makeMetas("alpha", "beta")
	got := sessions.PickByOrdinal("5", metas)
	if got != "5" {
		t.Errorf("out-of-range ordinal should be returned as-is, got %q", got)
	}
}

func TestPickByOrdinal_NonNumeric(t *testing.T) {
	metas := makeMetas("alpha", "beta")
	got := sessions.PickByOrdinal("alpha", metas)
	if got != "alpha" {
		t.Errorf("non-numeric token should be returned as-is, got %q", got)
	}
}

func TestPickByOrdinal_Zero(t *testing.T) {
	metas := makeMetas("alpha")
	got := sessions.PickByOrdinal("0", metas)
	if got != "0" {
		t.Errorf("zero ordinal should be returned as-is, got %q", got)
	}
}

func TestPickByOrdinal_Whitespace(t *testing.T) {
	metas := makeMetas("alpha", "beta")
	got := sessions.PickByOrdinal("  1  ", metas)
	if got != "alpha" {
		t.Errorf("whitespace-trimmed '1' should resolve to 'alpha', got %q", got)
	}
}

func TestPrintList_Empty(t *testing.T) {
	var sb strings.Builder
	sessions.PrintList(&sb, nil)
	if !strings.Contains(sb.String(), "No sessions") {
		t.Errorf("expected 'No sessions' message, got: %q", sb.String())
	}
}

func TestPrintList_ShowsOrdinals(t *testing.T) {
	var sb strings.Builder
	metas := makeMetas("alpha", "beta", "gamma")
	sessions.PrintList(&sb, metas)
	out := sb.String()
	for _, want := range []string{"1", "2", "3", "alpha", "beta", "gamma"} {
		if !strings.Contains(out, want) {
			t.Errorf("output missing %q:\n%s", want, out)
		}
	}
}

func TestPrintList_TruncatesLongTitle(t *testing.T) {
	var sb strings.Builder
	metas := []chat.SessionMeta{{
		ID:    "short",
		Title: "This is a very long title that exceeds the column width for display",
		UpdatedAt: time.Now(),
	}}
	sessions.PrintList(&sb, metas)
	out := sb.String()
	if strings.Contains(out, "This is a very long title that exceeds") {
		t.Error("expected long title to be truncated")
	}
	if !strings.Contains(out, "...") {
		t.Error("expected '...' truncation indicator")
	}
}

func TestPrintList_UsesTitleOverID(t *testing.T) {
	var sb strings.Builder
	metas := []chat.SessionMeta{
		{ID: "raw-id", Title: "Human Title", UpdatedAt: time.Now()},
	}
	sessions.PrintList(&sb, metas)
	out := sb.String()
	if !strings.Contains(out, "Human Title") {
		t.Errorf("expected 'Human Title' in output, got: %q", out)
	}
}
