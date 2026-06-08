package main

import (
	"bufio"
	"strings"
	"testing"
)

// newScanner builds a scanner over the given string with the same buffer
// settings used in runSession, so tests exercise the real configuration.
func newScanner(input string) *bufio.Scanner {
	sc := bufio.NewScanner(strings.NewReader(input))
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	return sc
}

func TestReadInput_SimpleLine(t *testing.T) {
	sc := newScanner("hello world\n")
	msg, ok := readInput(sc, nil)
	if !ok {
		t.Fatal("expected ok=true")
	}
	if msg != "hello world" {
		t.Errorf("got %q", msg)
	}
}

func TestReadInput_EOF(t *testing.T) {
	sc := newScanner("")
	_, ok := readInput(sc, nil)
	if ok {
		t.Fatal("expected ok=false on empty input")
	}
}

func TestReadInput_BackslashContinuation(t *testing.T) {
	sc := newScanner("line one\\\nline two\n")
	msg, ok := readInput(sc, nil)
	if !ok {
		t.Fatal("expected ok=true")
	}
	if msg != "line one\nline two" {
		t.Errorf("got %q", msg)
	}
}

func TestReadInput_MultipleContinuations(t *testing.T) {
	sc := newScanner("a\\\nb\\\nc\n")
	msg, ok := readInput(sc, nil)
	if !ok {
		t.Fatal("expected ok=true")
	}
	if msg != "a\nb\nc" {
		t.Errorf("got %q", msg)
	}
}

func TestReadInput_EOFAfterContinuation(t *testing.T) {
	// No trailing newline after the continuation — scanner hits EOF.
	// The accumulated content should still be returned with ok=true.
	sc := newScanner("partial\\")
	msg, ok := readInput(sc, nil)
	if !ok {
		t.Fatal("expected ok=true: EOF after continuation should flush")
	}
	// The backslash line was accumulated; the result is what was before it.
	if msg == "" {
		t.Error("expected non-empty result after EOF-terminated continuation")
	}
}

// TestReadInput_LargeInput is the regression test for the 64KB scanner limit
// fixed in Stage 1.3. It feeds a single line of ~200KB and verifies the
// scanner does not silently fail (which it would with the default MaxScanTokenSize).
func TestReadInput_LargeInput(t *testing.T) {
	const size = 200 * 1024 // 200KB — well above the old 64KB limit
	large := strings.Repeat("x", size) + "\n"

	sc := newScanner(large)
	msg, ok := readInput(sc, nil)
	if !ok {
		t.Fatal("expected ok=true for large input; scanner likely hit token size limit")
	}
	if len(msg) != size {
		t.Errorf("expected %d chars, got %d", size, len(msg))
	}
}

// TestReadInput_PromptContinuationCalled verifies the promptContinuation
// callback fires exactly once per continuation line (not on the first line).
func TestReadInput_PromptContinuationCalled(t *testing.T) {
	sc := newScanner("a\\\nb\\\nc\n")
	calls := 0
	readInput(sc, func() { calls++ })
	// Two continuation lines (after "a\" and "b\"), so callback fires twice.
	if calls != 2 {
		t.Errorf("expected 2 continuation prompt calls, got %d", calls)
	}
}

// TestReadInput_PromptNotCalledOnFirstLine ensures the callback is not
// invoked before reading the very first line.
func TestReadInput_PromptNotCalledOnFirstLine(t *testing.T) {
	sc := newScanner("hello\n")
	calls := 0
	readInput(sc, func() { calls++ })
	if calls != 0 {
		t.Errorf("expected 0 prompt calls for single-line input, got %d", calls)
	}
}
