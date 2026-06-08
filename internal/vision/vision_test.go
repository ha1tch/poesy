package vision_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ha1tch/poesy/internal/vision"
)

// minimalPNG is a valid 1×1 red PNG used to create real temp files in tests.
var minimalPNG = []byte{
	0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
	0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
	0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
	0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
	0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41,
	0x54, 0x08, 0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00,
	0x00, 0x00, 0x02, 0x00, 0x01, 0xE2, 0x21, 0xBC,
	0x33, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E,
	0x44, 0xAE, 0x42, 0x60, 0x82,
}

// writeTempImage creates a temp file with a given extension and returns its path.
func writeTempImage(t *testing.T, ext string) string {
	t.Helper()
	f, err := os.CreateTemp("", "poesy_vision_test_*"+ext)
	if err != nil {
		t.Fatalf("create temp file: %v", err)
	}
	if _, err := f.Write(minimalPNG); err != nil {
		t.Fatalf("write temp file: %v", err)
	}
	f.Close()
	t.Cleanup(func() { os.Remove(f.Name()) })
	return f.Name()
}

// =============================================================================
// ParseDirective — basic cases
// =============================================================================

func TestParseDirective_NotADirective(t *testing.T) {
	result, err := vision.ParseDirective("hello world")
	if err != nil {
		t.Fatalf("expected nil error for non-directive, got %v", err)
	}
	if result != nil {
		t.Fatal("expected nil result for non-directive line")
	}
}

func TestParseDirective_EmptyPath(t *testing.T) {
	_, err := vision.ParseDirective("# file:")
	if err == nil {
		t.Fatal("expected error for empty path")
	}
}

func TestParseDirective_LeadingWhitespace(t *testing.T) {
	result, err := vision.ParseDirective("   # file: /tmp/img.png   ")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result == nil {
		t.Fatal("expected non-nil result with leading whitespace")
	}
}

func TestParseDirective_UnsupportedFormat(t *testing.T) {
	_, err := vision.ParseDirective("# file: /home/user/document.pdf")
	if err == nil {
		t.Fatal("expected error for unsupported format")
	}
	if _, ok := err.(vision.ErrUnsupportedFormat); !ok {
		t.Errorf("expected ErrUnsupportedFormat, got %T: %v", err, err)
	}
}

func TestParseDirective_CaseInsensitiveExtension(t *testing.T) {
	result, err := vision.ParseDirective("# file: /home/user/PHOTO.JPG")
	if err != nil {
		t.Fatalf("unexpected error for uppercase extension: %v", err)
	}
	if result == nil {
		t.Fatal("expected non-nil result for uppercase .JPG")
	}
}

func TestParseDirective_AllSupportedExtensions(t *testing.T) {
	for _, ext := range []string{".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"} {
		line := "# file: /tmp/image" + ext
		result, err := vision.ParseDirective(line)
		if err != nil {
			t.Errorf("extension %s: unexpected error: %v", ext, err)
		}
		if result == nil {
			t.Errorf("extension %s: expected non-nil result", ext)
		}
	}
}

// ParseDirective does not check existence — that is intentional.
func TestParseDirective_DoesNotCheckExistence(t *testing.T) {
	_, err := vision.ParseDirective("# file: /nonexistent/path/image.png")
	if err != nil {
		t.Fatalf("ParseDirective should not check file existence: %v", err)
	}
}

// =============================================================================
// ParseDirective — path resolution
// =============================================================================

func TestParseDirective_PathIsAbsolute(t *testing.T) {
	result, err := vision.ParseDirective("# file: /tmp/photo.png")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !filepath.IsAbs(result.Path) {
		t.Errorf("expected absolute path, got %q", result.Path)
	}
}

func TestParseDirective_RelativePathMadeAbsolute(t *testing.T) {
	result, err := vision.ParseDirective("# file: ./subdir/photo.png")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !filepath.IsAbs(result.Path) {
		t.Errorf("expected absolute path from relative input, got %q", result.Path)
	}
}

func TestParseDirective_TildeExpansion(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("cannot determine home dir")
	}
	result, err := vision.ParseDirective("# file: ~/photos/cat.jpg")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.HasPrefix(result.Path, home) {
		t.Errorf("tilde not expanded: got %q, home is %q", result.Path, home)
	}
}

func TestParseDirective_PathCleaned(t *testing.T) {
	result, err := vision.ParseDirective("# file: /tmp//subdir/../photo.png")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// filepath.Clean removes double slashes and resolves ..
	if strings.Contains(result.Path, "//") || strings.Contains(result.Path, "..") {
		t.Errorf("path not cleaned: %q", result.Path)
	}
}

// =============================================================================
// ParseDirective — quoted paths (spaces in filenames)
// =============================================================================

func TestParseDirective_DoubleQuotedPathNoQuestion(t *testing.T) {
	result, err := vision.ParseDirective(`# file: "/home/user/my photos/cat.jpg"`)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result == nil {
		t.Fatal("expected non-nil result")
	}
	if result.Question != "" {
		t.Errorf("expected empty question, got %q", result.Question)
	}
	// Path should not contain quotes.
	if strings.Contains(result.Path, `"`) {
		t.Errorf("path still contains quotes: %q", result.Path)
	}
	if !strings.Contains(result.Path, "my photos") {
		t.Errorf("space in path not preserved: %q", result.Path)
	}
}

func TestParseDirective_DoubleQuotedPathWithQuestion(t *testing.T) {
	result, err := vision.ParseDirective(`# file: "/home/user/my photos/cat.jpg" what breed is this?`)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(result.Path, "my photos") {
		t.Errorf("space in path not preserved: %q", result.Path)
	}
	if result.Question != "what breed is this?" {
		t.Errorf("question mismatch: got %q", result.Question)
	}
}

func TestParseDirective_SingleQuotedPath(t *testing.T) {
	result, err := vision.ParseDirective("# file: '/home/user/my photos/cat.jpg' any cats?")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(result.Path, "my photos") {
		t.Errorf("space in path not preserved: %q", result.Path)
	}
	if result.Question != "any cats?" {
		t.Errorf("question mismatch: got %q", result.Question)
	}
}

func TestParseDirective_UnterminatedQuote(t *testing.T) {
	_, err := vision.ParseDirective(`# file: "/home/user/my photos/cat.jpg`)
	if err == nil {
		t.Fatal("expected error for unterminated quote")
	}
}

// =============================================================================
// ParseDirective — unquoted path with question
// =============================================================================

func TestParseDirective_UnquotedPathAndQuestion(t *testing.T) {
	result, err := vision.ParseDirective("# file: /home/user/photo.jpg what's in the background?")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.HasSuffix(result.Path, "photo.jpg") {
		t.Errorf("path mismatch: got %q", result.Path)
	}
	if result.Question != "what's in the background?" {
		t.Errorf("question mismatch: got %q", result.Question)
	}
}

func TestParseDirective_UnquotedPathOnly(t *testing.T) {
	result, err := vision.ParseDirective("# file: /home/user/photo.jpg")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.HasSuffix(result.Path, "photo.jpg") {
		t.Errorf("path mismatch: got %q", result.Path)
	}
	if result.Question != "" {
		t.Errorf("expected empty question, got %q", result.Question)
	}
}

// =============================================================================
// ParseDirective — real file round-trip
// =============================================================================

func TestParseDirective_RealFile(t *testing.T) {
	path := writeTempImage(t, ".png")
	line := "# file: " + path + " what colour is this pixel?"
	result, err := vision.ParseDirective(line)
	if err != nil {
		t.Fatalf("ParseDirective: %v", err)
	}
	if result.Path != path {
		t.Errorf("path mismatch: got %q want %q", result.Path, path)
	}
	if result.Question != "what colour is this pixel?" {
		t.Errorf("question mismatch: %q", result.Question)
	}
}

// =============================================================================
// Prompt
// =============================================================================

func TestImageInput_Prompt_DefaultWhenNoQuestion(t *testing.T) {
	img := vision.ImageInput{Path: "/tmp/x.png", Question: ""}
	if img.Prompt() != vision.DefaultPrompt {
		t.Errorf("expected default prompt, got %q", img.Prompt())
	}
}

func TestImageInput_Prompt_UsesQuestion(t *testing.T) {
	img := vision.ImageInput{Path: "/tmp/x.png", Question: "how many cats?"}
	if img.Prompt() != "how many cats?" {
		t.Errorf("expected user question, got %q", img.Prompt())
	}
}

// =============================================================================
// DetectImplicitImage
// =============================================================================

func TestDetectImplicitImage_NotAnImage(t *testing.T) {
	result, err := vision.DetectImplicitImage("just a normal question")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result != nil {
		t.Fatal("expected nil for non-image input")
	}
}

func TestDetectImplicitImage_NonExistentFile(t *testing.T) {
	// Right extension, but file doesn't exist — should return nil, nil.
	result, err := vision.DetectImplicitImage("/nonexistent/path/image.png")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result != nil {
		t.Fatal("expected nil for non-existent file")
	}
}

func TestDetectImplicitImage_ExistingFileNoQuestion(t *testing.T) {
	path := writeTempImage(t, ".jpg")
	result, err := vision.DetectImplicitImage(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result == nil {
		t.Fatal("expected non-nil for existing image file")
	}
	if result.Path != path {
		t.Errorf("path mismatch: got %q want %q", result.Path, path)
	}
	if result.Question != "" {
		t.Errorf("expected empty question, got %q", result.Question)
	}
}

func TestDetectImplicitImage_ExistingFileWithQuestion(t *testing.T) {
	path := writeTempImage(t, ".png")
	input := "What breed is this dog?\n" + path
	result, err := vision.DetectImplicitImage(input)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result == nil {
		t.Fatal("expected non-nil result")
	}
	if result.Question != "What breed is this dog?" {
		t.Errorf("question mismatch: got %q", result.Question)
	}
	if result.Path != path {
		t.Errorf("path mismatch: got %q want %q", result.Path, path)
	}
}

func TestDetectImplicitImage_MultiLineQuestionWithFile(t *testing.T) {
	path := writeTempImage(t, ".png")
	input := "Line one of the question.\nLine two of the question.\n" + path
	result, err := vision.DetectImplicitImage(input)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result == nil {
		t.Fatal("expected non-nil result")
	}
	if result.Question != "Line one of the question.\nLine two of the question." {
		t.Errorf("question mismatch: got %q", result.Question)
	}
}

func TestDetectImplicitImage_UnsupportedExtensionIgnored(t *testing.T) {
	// .pdf is not a supported image — should be ignored even if the file exists.
	f, err := os.CreateTemp("", "poesy_test_*.pdf")
	if err != nil {
		t.Fatalf("create temp: %v", err)
	}
	f.Close()
	defer os.Remove(f.Name())

	result, err := vision.DetectImplicitImage(f.Name())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result != nil {
		t.Fatal("expected nil for unsupported extension")
	}
}

func TestDetectImplicitImage_TildeExpansion(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("cannot determine home dir")
	}
	// Create a real file in the home dir so stat passes.
	f, err := os.CreateTemp(home, "poesy_vision_test_*.jpg")
	if err != nil {
		t.Skip("cannot write to home dir")
	}
	f.Write(minimalPNG)
	f.Close()
	defer os.Remove(f.Name())

	tildeInput := "~/"+filepath.Base(f.Name())
	result, err := vision.DetectImplicitImage(tildeInput)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result == nil {
		t.Fatal("expected non-nil result for tilde-expanded path")
	}
	if !strings.HasPrefix(result.Path, home) {
		t.Errorf("tilde not expanded: got %q", result.Path)
	}
}

func TestDetectImplicitImage_PathIsAbsolute(t *testing.T) {
	path := writeTempImage(t, ".webp")
	result, err := vision.DetectImplicitImage(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result != nil && !filepath.IsAbs(result.Path) {
		t.Errorf("expected absolute path, got %q", result.Path)
	}
}
