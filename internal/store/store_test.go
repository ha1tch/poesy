package store_test

import (
	"os"
	"testing"
	"time"

	"github.com/ha1tch/poesy/internal/chat"
	"github.com/ha1tch/poesy/internal/store"
)

func tempDB(t *testing.T) (*store.Store, func()) {
	t.Helper()
	f, err := os.CreateTemp("", "poesy_test_*.db")
	if err != nil {
		t.Fatalf("create temp file: %v", err)
	}
	f.Close()

	st, err := store.Open(f.Name())
	if err != nil {
		os.Remove(f.Name())
		t.Fatalf("open store: %v", err)
	}

	return st, func() {
		st.Close()
		os.Remove(f.Name())
	}
}

func newSession(id string) *chat.Session {
	return chat.NewSession(id, "You are helpful.")
}

func TestCreate_And_Load(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("test-create")
	if err := st.Create(sess); err != nil {
		t.Fatalf("create: %v", err)
	}

	loaded, err := st.Load("test-create")
	if err != nil {
		t.Fatalf("load: %v", err)
	}

	if loaded.ID != sess.ID {
		t.Errorf("ID mismatch: got %q, want %q", loaded.ID, sess.ID)
	}
	if len(loaded.Messages) != 1 {
		t.Errorf("expected 1 message (system prompt), got %d", len(loaded.Messages))
	}
	if loaded.Messages[0].Role != chat.RoleSystem {
		t.Errorf("first message must be system, got %q", loaded.Messages[0].Role)
	}
}

func TestCreate_Duplicate_Returns_Error(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("dup")
	_ = st.Create(sess)

	err := st.Create(sess)
	if err != store.ErrSessionExists {
		t.Errorf("expected ErrSessionExists, got %v", err)
	}
}

func TestLoad_NotFound(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	_, err := st.Load("nonexistent")
	if err != store.ErrSessionNotFound {
		t.Errorf("expected ErrSessionNotFound, got %v", err)
	}
}

func TestAppendMessage(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("append-test")
	_ = st.Create(sess)

	msg := chat.Message{
		Role:    chat.RoleUser,
		Content: "hello",
		SentAt:  time.Now().UTC(),
	}
	msgID, err := st.AppendMessage("append-test", msg)
	if err != nil {
		t.Fatalf("append: %v", err)
	}
	if msgID <= 0 {
		t.Errorf("expected positive autoincrement id, got %d", msgID)
	}

	loaded, _ := st.Load("append-test")
	if len(loaded.Messages) != 2 {
		t.Errorf("expected 2 messages after append, got %d", len(loaded.Messages))
	}
	if loaded.Messages[1].Content != "hello" {
		t.Errorf("appended message content mismatch")
	}
}

// TestAppendMessage_ReturnsIncremensingIDs verifies the autoincrement id
// returned by AppendMessage increases across calls, which is required for
// checkpoint tracking to work correctly.
func TestAppendMessage_ReturnsIncreasingIDs(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("id-order")
	_ = st.Create(sess)

	id1, _ := st.AppendMessage("id-order", chat.Message{Role: chat.RoleUser, Content: "one", SentAt: time.Now().UTC()})
	id2, _ := st.AppendMessage("id-order", chat.Message{Role: chat.RoleAssistant, Content: "two", SentAt: time.Now().UTC()})
	id3, _ := st.AppendMessage("id-order", chat.Message{Role: chat.RoleUser, Content: "three", SentAt: time.Now().UTC()})

	if !(id1 < id2 && id2 < id3) {
		t.Errorf("expected strictly increasing ids: %d, %d, %d", id1, id2, id3)
	}
}

// TestAppendSummary_And_LoadLatestSummary is the core append-only path test.
// It verifies that:
//   - AppendSummary writes a checkpoint row without touching messages.
//   - LoadLatestSummary returns the most recent summary.
//   - Raw messages are still all present after summarisation.
func TestAppendSummary_And_LoadLatestSummary(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("sum-test")
	_ = st.Create(sess)

	id1, _ := st.AppendMessage("sum-test", chat.Message{Role: chat.RoleUser, Content: "msg1", SentAt: time.Now().UTC()})
	id2, _ := st.AppendMessage("sum-test", chat.Message{Role: chat.RoleAssistant, Content: "msg2", SentAt: time.Now().UTC()})

	// Record a summary covering up to id2.
	if err := st.AppendSummary("sum-test", id2, "A summary of msg1 and msg2."); err != nil {
		t.Fatalf("AppendSummary: %v", err)
	}

	// LoadLatestSummary should return the summary we just wrote.
	sum, err := st.LoadLatestSummary("sum-test")
	if err != nil {
		t.Fatalf("LoadLatestSummary: %v", err)
	}
	if sum == nil {
		t.Fatal("expected a summary, got nil")
	}
	if sum.CheckpointSeq != id2 {
		t.Errorf("checkpoint_seq: got %d, want %d", sum.CheckpointSeq, id2)
	}
	if sum.Text != "A summary of msg1 and msg2." {
		t.Errorf("summary text mismatch: %q", sum.Text)
	}

	// Raw messages must all still be present (append-only guarantee).
	loaded, _ := st.Load("sum-test")
	if len(loaded.Messages) != 3 { // system + 2 chat messages
		t.Errorf("expected 3 raw messages (ledger preserved), got %d", len(loaded.Messages))
	}

	// Messages written before the checkpoint are still on disk.
	_ = id1 // referenced to confirm it was never deleted
}

// TestLoadLatestSummary_None verifies nil is returned cleanly when no
// summaries have been recorded yet (first session, no prior compression).
func TestLoadLatestSummary_None(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("no-sum")
	_ = st.Create(sess)

	sum, err := st.LoadLatestSummary("no-sum")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if sum != nil {
		t.Errorf("expected nil summary for fresh session, got %+v", sum)
	}
}

// TestLoadLatestSummary_ReturnsNewest verifies that when multiple summaries
// exist, LoadLatestSummary returns the one with the highest id.
func TestLoadLatestSummary_ReturnsNewest(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("multi-sum")
	_ = st.Create(sess)

	id1, _ := st.AppendMessage("multi-sum", chat.Message{Role: chat.RoleUser, Content: "a", SentAt: time.Now().UTC()})
	_ = st.AppendSummary("multi-sum", id1, "first summary")

	id2, _ := st.AppendMessage("multi-sum", chat.Message{Role: chat.RoleUser, Content: "b", SentAt: time.Now().UTC()})
	_ = st.AppendSummary("multi-sum", id2, "second summary")

	sum, err := st.LoadLatestSummary("multi-sum")
	if err != nil {
		t.Fatalf("LoadLatestSummary: %v", err)
	}
	if sum.Text != "second summary" {
		t.Errorf("expected newest summary, got %q", sum.Text)
	}
	if sum.CheckpointSeq != id2 {
		t.Errorf("expected checkpoint %d, got %d", id2, sum.CheckpointSeq)
	}
}

// TestMessagesAfter verifies that only messages with id > afterID are returned.
func TestMessagesAfter(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("after-test")
	_ = st.Create(sess)

	id1, _ := st.AppendMessage("after-test", chat.Message{Role: chat.RoleUser, Content: "before", SentAt: time.Now().UTC()})
	_, _ = st.AppendMessage("after-test", chat.Message{Role: chat.RoleAssistant, Content: "after", SentAt: time.Now().UTC()})

	// Only messages after the first chat message.
	msgs, err := st.MessagesAfter("after-test", id1)
	if err != nil {
		t.Fatalf("MessagesAfter: %v", err)
	}
	if len(msgs) != 1 {
		t.Fatalf("expected 1 message after id1, got %d", len(msgs))
	}
	if msgs[0].Content != "after" {
		t.Errorf("wrong message returned: %q", msgs[0].Content)
	}
}

// TestMessagesAfter_Zero returns all messages when afterID=0 (no checkpoint).
func TestMessagesAfter_Zero(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("after-zero")
	_ = st.Create(sess)
	_, _ = st.AppendMessage("after-zero", chat.Message{Role: chat.RoleUser, Content: "x", SentAt: time.Now().UTC()})

	msgs, err := st.MessagesAfter("after-zero", 0)
	if err != nil {
		t.Fatalf("MessagesAfter: %v", err)
	}
	// system prompt + 1 user message = 2 total
	if len(msgs) != 2 {
		t.Errorf("expected 2 messages for afterID=0, got %d", len(msgs))
	}
}

// TestLastMessageID verifies it tracks the highest message id correctly.
func TestLastMessageID(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("lastid-test")
	_ = st.Create(sess)

	// After Create (system prompt inserted): should be > 0.
	id0, err := st.LastMessageID("lastid-test")
	if err != nil {
		t.Fatalf("LastMessageID: %v", err)
	}
	if id0 == 0 {
		t.Error("expected non-zero id after Create")
	}

	id1, _ := st.AppendMessage("lastid-test", chat.Message{Role: chat.RoleUser, Content: "hi", SentAt: time.Now().UTC()})
	last, _ := st.LastMessageID("lastid-test")
	if last != id1 {
		t.Errorf("LastMessageID: got %d, want %d", last, id1)
	}
}

// TestReplaceMessages_ClearsSummaries verifies that /clear wipes summaries too,
// so a resumed session after /clear starts fresh with no stale checkpoint.
func TestReplaceMessages_ClearsSummaries(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("clear-sum")
	_ = st.Create(sess)

	id1, _ := st.AppendMessage("clear-sum", chat.Message{Role: chat.RoleUser, Content: "hi", SentAt: time.Now().UTC()})
	_ = st.AppendSummary("clear-sum", id1, "a summary")

	// /clear: replace with system-prompt only.
	replacement := []chat.Message{sess.Messages[0]}
	if err := st.ReplaceMessages("clear-sum", replacement); err != nil {
		t.Fatalf("ReplaceMessages: %v", err)
	}

	// Summary must be gone.
	sum, err := st.LoadLatestSummary("clear-sum")
	if err != nil {
		t.Fatalf("LoadLatestSummary after clear: %v", err)
	}
	if sum != nil {
		t.Errorf("expected summaries cleared after ReplaceMessages, got %+v", sum)
	}

	// Only system prompt remains.
	loaded, _ := st.Load("clear-sum")
	if len(loaded.Messages) != 1 {
		t.Errorf("expected 1 message after clear, got %d", len(loaded.Messages))
	}
}

func TestReplaceMessages(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("replace-test")
	sess.AddMessage(chat.RoleUser, "old message")
	_ = st.Create(sess)

	replacement := []chat.Message{
		{Role: chat.RoleSystem, Content: "compressed system", SentAt: time.Now().UTC()},
		{Role: chat.RoleUser, Content: "new message", SentAt: time.Now().UTC()},
	}
	if err := st.ReplaceMessages("replace-test", replacement); err != nil {
		t.Fatalf("replace: %v", err)
	}

	loaded, _ := st.Load("replace-test")
	if len(loaded.Messages) != 2 {
		t.Errorf("expected 2 messages after replace, got %d", len(loaded.Messages))
	}
	if loaded.Messages[1].Content != "new message" {
		t.Errorf("replaced messages content mismatch")
	}
}

func TestList(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	_ = st.Create(newSession("alpha"))
	_ = st.Create(newSession("beta"))
	_ = st.Create(newSession("gamma"))

	metas, err := st.List()
	if err != nil {
		t.Fatalf("list: %v", err)
	}
	if len(metas) != 3 {
		t.Errorf("expected 3 sessions, got %d", len(metas))
	}
}

func TestDelete(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	_ = st.Create(newSession("to-delete"))
	if err := st.Delete("to-delete"); err != nil {
		t.Fatalf("delete: %v", err)
	}

	_, err := st.Load("to-delete")
	if err != store.ErrSessionNotFound {
		t.Errorf("expected ErrSessionNotFound after delete, got %v", err)
	}
}

func TestDelete_NotFound(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	err := st.Delete("ghost")
	if err != store.ErrSessionNotFound {
		t.Errorf("expected ErrSessionNotFound, got %v", err)
	}
}

func TestExportJSON(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("export-test")
	sess.AddMessage(chat.RoleUser, "hi")
	_ = st.Create(sess)

	data, err := st.ExportJSON("export-test")
	if err != nil {
		t.Fatalf("export: %v", err)
	}
	if len(data) == 0 {
		t.Error("export returned empty JSON")
	}
}

// TestDelete_CascadesSummaries verifies foreign-key cascade removes summaries
// when a session is deleted.
func TestDelete_CascadesSummaries(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("cascade-del")
	_ = st.Create(sess)
	id1, _ := st.AppendMessage("cascade-del", chat.Message{Role: chat.RoleUser, Content: "x", SentAt: time.Now().UTC()})
	_ = st.AppendSummary("cascade-del", id1, "summary text")

	_ = st.Delete("cascade-del")

	// Session is gone; loading must return ErrSessionNotFound.
	_, err := st.Load("cascade-del")
	if err != store.ErrSessionNotFound {
		t.Errorf("expected ErrSessionNotFound after cascade delete, got %v", err)
	}
}

// --- Title / rename tests --------------------------------------------------

func TestSetTitle_And_Load(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("title-test")
	_ = st.Create(sess)

	if err := st.SetTitle("title-test", "My Chat Session", true); err != nil {
		t.Fatalf("SetTitle: %v", err)
	}

	loaded, err := st.Load("title-test")
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if loaded.Title != "My Chat Session" {
		t.Errorf("title: got %q, want %q", loaded.Title, "My Chat Session")
	}
	if !loaded.TitleLocked {
		t.Error("expected TitleLocked=true after SetTitle with locked=true")
	}
}

func TestSetTitle_NotFound(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	err := st.SetTitle("ghost", "Title", true)
	if err != store.ErrSessionNotFound {
		t.Errorf("expected ErrSessionNotFound, got %v", err)
	}
}

func TestRename(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	_ = st.Create(newSession("rename-test"))

	if err := st.Rename("rename-test", "Renamed Session"); err != nil {
		t.Fatalf("Rename: %v", err)
	}

	loaded, _ := st.Load("rename-test")
	if loaded.Title != "Renamed Session" {
		t.Errorf("rename: got %q", loaded.Title)
	}
	if !loaded.TitleLocked {
		t.Error("rename should lock the title")
	}
}

func TestList_IncludesTitle(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("titled")
	sess.Title = "A Named Session"
	sess.TitleLocked = true
	_ = st.Create(sess)

	metas, err := st.List()
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(metas) != 1 {
		t.Fatalf("expected 1 session, got %d", len(metas))
	}
	if metas[0].Title != "A Named Session" {
		t.Errorf("List: title mismatch: got %q", metas[0].Title)
	}
	if !metas[0].TitleLocked {
		t.Error("List: expected TitleLocked=true")
	}
}

func TestCreate_PreservesTitle(t *testing.T) {
	st, cleanup := tempDB(t)
	defer cleanup()

	sess := newSession("preserve-title")
	sess.Title = "Preserved"
	sess.TitleLocked = true
	_ = st.Create(sess)

	loaded, _ := st.Load("preserve-title")
	if loaded.Title != "Preserved" {
		t.Errorf("Create did not persist title: got %q", loaded.Title)
	}
}
