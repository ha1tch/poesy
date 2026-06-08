package chat_test

import (
	"strings"
	"testing"

	"github.com/ha1tch/poesy/internal/chat"
)

func TestSanitiseTitle_Normal(t *testing.T) {
	got, errMsg := chat.SanitiseTitle("Hello World")
	if errMsg != "" {
		t.Fatalf("unexpected error: %s", errMsg)
	}
	if got != "Hello World" {
		t.Errorf("got %q", got)
	}
}

func TestSanitiseTitle_TrimsWhitespace(t *testing.T) {
	got, errMsg := chat.SanitiseTitle("  hello  ")
	if errMsg != "" {
		t.Fatalf("unexpected error: %s", errMsg)
	}
	if got != "hello" {
		t.Errorf("got %q", got)
	}
}

func TestSanitiseTitle_CollapsesInteriorWhitespace(t *testing.T) {
	got, _ := chat.SanitiseTitle("hello   world")
	if got != "hello world" {
		t.Errorf("expected collapsed whitespace, got %q", got)
	}
}

func TestSanitiseTitle_TabsAndNewlines(t *testing.T) {
	got, _ := chat.SanitiseTitle("hello\tworld\nnew")
	if got != "hello world new" {
		t.Errorf("expected tabs/newlines replaced, got %q", got)
	}
}

func TestSanitiseTitle_Empty(t *testing.T) {
	_, errMsg := chat.SanitiseTitle("")
	if errMsg == "" {
		t.Error("expected error for empty title")
	}
}

func TestSanitiseTitle_AllWhitespace(t *testing.T) {
	_, errMsg := chat.SanitiseTitle("   \t  ")
	if errMsg == "" {
		t.Error("expected error for all-whitespace title")
	}
}

func TestSanitiseTitle_Truncates(t *testing.T) {
	long := strings.Repeat("a", chat.MaxTitleLen+10)
	got, errMsg := chat.SanitiseTitle(long)
	if errMsg != "" {
		t.Fatalf("unexpected error: %s", errMsg)
	}
	if len([]rune(got)) > chat.MaxTitleLen {
		t.Errorf("title not truncated: len=%d", len([]rune(got)))
	}
}

func TestSanitiseTitle_UnicodePreserved(t *testing.T) {
	got, errMsg := chat.SanitiseTitle("Café au lait")
	if errMsg != "" {
		t.Fatalf("unexpected error: %s", errMsg)
	}
	if got != "Café au lait" {
		t.Errorf("unicode not preserved: got %q", got)
	}
}

func TestSanitiseTitle_StripNonPrintable(t *testing.T) {
	// BEL character (0x07) should be stripped.
	got, _ := chat.SanitiseTitle("hello\x07world")
	if strings.Contains(got, "\x07") {
		t.Errorf("non-printable not stripped: got %q", got)
	}
}
