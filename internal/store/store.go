// Package store provides SQLite-backed persistence for chat sessions.
//
// Design: the messages table is an append-only ledger. Summarisation no longer
// deletes rows; instead it writes a row to the summaries table that records
// which message id the summary covers up to (checkpoint_seq). On resume,
// chatRound loads the latest summary and reconstructs the API window from
// (summary text + messages whose id > checkpoint_seq), preserving the full
// raw history indefinitely.
//
// ReplaceMessages is kept for the /clear command, which intentionally
// truncates the history to the system prompt only.
package store

import (
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/ha1tch/poesy/internal/chat"
	_ "github.com/mattn/go-sqlite3"
)

// ErrSessionNotFound is returned when a session ID does not exist.
var ErrSessionNotFound = errors.New("store: session not found")

// ErrSessionExists is returned when creating a session with a duplicate ID.
var ErrSessionExists = errors.New("store: session already exists")

// Summary is a single summarisation checkpoint for a session.
type Summary struct {
	// ID is the autoincrement primary key of the summaries row.
	ID int64
	// CheckpointSeq is the id of the last messages row covered by this summary.
	// Messages with id > CheckpointSeq are the "live" tail not yet summarised.
	CheckpointSeq int64
	// Text is the summary produced by the LLM.
	Text string
	// CreatedAt is when the summary was written.
	CreatedAt time.Time
}

// Store persists sessions in a local SQLite database.
type Store struct {
	db *sql.DB
}

// Open opens (or creates) the SQLite database at the given path.
func Open(path string) (*Store, error) {
	db, err := sql.Open("sqlite3", path+"?_journal_mode=WAL&_foreign_keys=on")
	if err != nil {
		return nil, fmt.Errorf("store: open: %w", err)
	}
	s := &Store{db: db}
	if err := s.migrate(); err != nil {
		db.Close()
		return nil, err
	}
	return s, nil
}

// Close closes the underlying database connection.
func (s *Store) Close() error {
	return s.db.Close()
}

// migrate creates the schema if it does not already exist, and applies any
// incremental ALTER TABLE upgrades needed for databases created by older
// versions of poesy.
func (s *Store) migrate() error {
	const schema = `
	CREATE TABLE IF NOT EXISTS sessions (
		id           TEXT PRIMARY KEY,
		title        TEXT NOT NULL DEFAULT '',
		title_locked INTEGER NOT NULL DEFAULT 0,
		created_at   TEXT NOT NULL,
		updated_at   TEXT NOT NULL
	);

	CREATE TABLE IF NOT EXISTS messages (
		id         INTEGER PRIMARY KEY AUTOINCREMENT,
		session_id TEXT    NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
		role       TEXT    NOT NULL,
		content    TEXT    NOT NULL,
		sent_at    TEXT    NOT NULL
	);

	CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);

	-- append-only summarisation checkpoints; never mutates messages rows
	CREATE TABLE IF NOT EXISTS summaries (
		id             INTEGER PRIMARY KEY AUTOINCREMENT,
		session_id     TEXT    NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
		checkpoint_seq INTEGER NOT NULL,  -- last messages.id covered by this summary
		text           TEXT    NOT NULL,
		created_at     TEXT    NOT NULL
	);

	CREATE INDEX IF NOT EXISTS idx_summaries_session ON summaries(session_id);
	`
	if _, err := s.db.Exec(schema); err != nil {
		return fmt.Errorf("store: migrate: %w", err)
	}

	// Incremental upgrades: add columns that may be absent in older databases.
	// ALTER TABLE IF NOT EXISTS ... ADD COLUMN is not supported until SQLite 3.37;
	// we guard with a pragma-based column check for wider compatibility.
	for _, col := range []struct{ table, column, def string }{
		{"sessions", "title", "TEXT NOT NULL DEFAULT ''"},
		{"sessions", "title_locked", "INTEGER NOT NULL DEFAULT 0"},
	} {
		if err := s.ensureColumn(col.table, col.column, col.def); err != nil {
			return err
		}
	}

	return nil
}

// ensureColumn adds a column to a table if it does not already exist.
func (s *Store) ensureColumn(table, column, def string) error {
	rows, err := s.db.Query(fmt.Sprintf("PRAGMA table_info(%s)", table))
	if err != nil {
		return fmt.Errorf("store: pragma table_info %s: %w", table, err)
	}
	defer rows.Close()
	for rows.Next() {
		var cid int
		var name, typ string
		var notnull int
		var dflt sql.NullString
		var pk int
		if err := rows.Scan(&cid, &name, &typ, &notnull, &dflt, &pk); err != nil {
			return fmt.Errorf("store: scan table_info: %w", err)
		}
		if name == column {
			return nil // already exists
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
	_, err = s.db.Exec(fmt.Sprintf("ALTER TABLE %s ADD COLUMN %s %s", table, column, def))
	if err != nil {
		return fmt.Errorf("store: add column %s.%s: %w", table, column, err)
	}
	return nil
}

// Create inserts a new session. Returns ErrSessionExists if the ID is taken.
func (s *Store) Create(sess *chat.Session) error {
	tx, err := s.db.Begin()
	if err != nil {
		return fmt.Errorf("store: create: %w", err)
	}
	defer tx.Rollback()

	var exists int
	_ = tx.QueryRow("SELECT COUNT(*) FROM sessions WHERE id = ?", sess.ID).Scan(&exists)
	if exists > 0 {
		return ErrSessionExists
	}

	_, err = tx.Exec(
		"INSERT INTO sessions (id, title, title_locked, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
		sess.ID, sess.Title, boolToInt(sess.TitleLocked),
		sess.CreatedAt.Format(time.RFC3339Nano), sess.UpdatedAt.Format(time.RFC3339Nano),
	)
	if err != nil {
		return fmt.Errorf("store: create session row: %w", err)
	}

	for _, m := range sess.Messages {
		if err := insertMessage(tx, sess.ID, m); err != nil {
			return err
		}
	}

	return tx.Commit()
}

// Load retrieves a full session by ID. Returns ErrSessionNotFound if absent.
func (s *Store) Load(id string) (*chat.Session, error) {
	row := s.db.QueryRow(
		"SELECT id, title, title_locked, created_at, updated_at FROM sessions WHERE id = ?", id)

	var sess chat.Session
	var titleLocked int
	var createdStr, updatedStr string
	if err := row.Scan(&sess.ID, &sess.Title, &titleLocked, &createdStr, &updatedStr); err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return nil, ErrSessionNotFound
		}
		return nil, fmt.Errorf("store: load session: %w", err)
	}
	sess.TitleLocked = titleLocked != 0

	var parseErr error
	sess.CreatedAt, parseErr = time.Parse(time.RFC3339Nano, createdStr)
	if parseErr != nil {
		return nil, fmt.Errorf("store: parse created_at: %w", parseErr)
	}
	sess.UpdatedAt, parseErr = time.Parse(time.RFC3339Nano, updatedStr)
	if parseErr != nil {
		return nil, fmt.Errorf("store: parse updated_at: %w", parseErr)
	}

	rows, err := s.db.Query(
		"SELECT role, content, sent_at FROM messages WHERE session_id = ? ORDER BY id ASC", id)
	if err != nil {
		return nil, fmt.Errorf("store: load messages: %w", err)
	}
	defer rows.Close()

	for rows.Next() {
		var m chat.Message
		var sentStr string
		if err := rows.Scan((*string)(&m.Role), &m.Content, &sentStr); err != nil {
			return nil, fmt.Errorf("store: scan message: %w", err)
		}
		m.SentAt, _ = time.Parse(time.RFC3339Nano, sentStr)
		sess.Messages = append(sess.Messages, m)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("store: iterate messages: %w", err)
	}

	return &sess, nil
}

// SetTitle updates the title and title_locked flag for a session.
// It does not touch messages or the updated_at timestamp.
func (s *Store) SetTitle(sessionID, title string, locked bool) error {
	res, err := s.db.Exec(
		"UPDATE sessions SET title = ?, title_locked = ? WHERE id = ?",
		title, boolToInt(locked), sessionID,
	)
	if err != nil {
		return fmt.Errorf("store: set title: %w", err)
	}
	n, _ := res.RowsAffected()
	if n == 0 {
		return ErrSessionNotFound
	}
	return nil
}

// Rename changes the display title of a session and marks it as locked.
// It is the store-level implementation of the `rename` CLI subcommand.
func (s *Store) Rename(sessionID, title string) error {
	return s.SetTitle(sessionID, title, true)
}

// AppendMessage adds a single message to an existing session.
func (s *Store) AppendMessage(sessionID string, m chat.Message) (int64, error) {
	tx, err := s.db.Begin()
	if err != nil {
		return 0, fmt.Errorf("store: append: %w", err)
	}
	defer tx.Rollback()

	msgID, err := insertMessageReturnID(tx, sessionID, m)
	if err != nil {
		return 0, err
	}

	_, err = tx.Exec(
		"UPDATE sessions SET updated_at = ? WHERE id = ?",
		m.SentAt.Format(time.RFC3339Nano), sessionID,
	)
	if err != nil {
		return 0, fmt.Errorf("store: update session updated_at: %w", err)
	}

	if err := tx.Commit(); err != nil {
		return 0, fmt.Errorf("store: append commit: %w", err)
	}
	return msgID, nil
}

// AppendSummary records a new summarisation checkpoint without touching messages.
func (s *Store) AppendSummary(sessionID string, afterMsgID int64, text string) error {
	now := time.Now().UTC().Format(time.RFC3339Nano)
	_, err := s.db.Exec(
		"INSERT INTO summaries (session_id, checkpoint_seq, text, created_at) VALUES (?, ?, ?, ?)",
		sessionID, afterMsgID, text, now,
	)
	if err != nil {
		return fmt.Errorf("store: append summary: %w", err)
	}
	return nil
}

// LoadLatestSummary returns the most recent Summary for a session, or nil if none exist.
func (s *Store) LoadLatestSummary(sessionID string) (*Summary, error) {
	row := s.db.QueryRow(`
		SELECT id, checkpoint_seq, text, created_at
		FROM summaries
		WHERE session_id = ?
		ORDER BY id DESC
		LIMIT 1
	`, sessionID)

	var sum Summary
	var createdStr string
	err := row.Scan(&sum.ID, &sum.CheckpointSeq, &sum.Text, &createdStr)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return nil, nil
		}
		return nil, fmt.Errorf("store: load latest summary: %w", err)
	}
	sum.CreatedAt, _ = time.Parse(time.RFC3339Nano, createdStr)
	return &sum, nil
}

// MessagesAfter returns messages for a session whose autoincrement id is
// strictly greater than afterID, in insertion order.
func (s *Store) MessagesAfter(sessionID string, afterID int64) ([]chat.Message, error) {
	rows, err := s.db.Query(
		"SELECT role, content, sent_at FROM messages WHERE session_id = ? AND id > ? ORDER BY id ASC",
		sessionID, afterID,
	)
	if err != nil {
		return nil, fmt.Errorf("store: messages after: %w", err)
	}
	defer rows.Close()

	var msgs []chat.Message
	for rows.Next() {
		var m chat.Message
		var sentStr string
		if err := rows.Scan((*string)(&m.Role), &m.Content, &sentStr); err != nil {
			return nil, fmt.Errorf("store: scan message after: %w", err)
		}
		m.SentAt, _ = time.Parse(time.RFC3339Nano, sentStr)
		msgs = append(msgs, m)
	}
	return msgs, rows.Err()
}

// LastMessageID returns the autoincrement id of the most recent message for a
// session, or 0 if no messages exist.
func (s *Store) LastMessageID(sessionID string) (int64, error) {
	var id int64
	err := s.db.QueryRow(
		"SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id = ?", sessionID,
	).Scan(&id)
	if err != nil {
		return 0, fmt.Errorf("store: last message id: %w", err)
	}
	return id, nil
}

// ReplaceMessages replaces all messages for a session and clears any summaries.
// This is only used by the /clear command.
func (s *Store) ReplaceMessages(sessionID string, messages []chat.Message) error {
	tx, err := s.db.Begin()
	if err != nil {
		return fmt.Errorf("store: replace: %w", err)
	}
	defer tx.Rollback()

	_, err = tx.Exec("DELETE FROM summaries WHERE session_id = ?", sessionID)
	if err != nil {
		return fmt.Errorf("store: clear summaries on replace: %w", err)
	}

	_, err = tx.Exec("DELETE FROM messages WHERE session_id = ?", sessionID)
	if err != nil {
		return fmt.Errorf("store: delete old messages: %w", err)
	}

	for _, m := range messages {
		if _, err := insertMessageReturnID(tx, sessionID, m); err != nil {
			return err
		}
	}

	now := time.Now().UTC().Format(time.RFC3339Nano)
	_, err = tx.Exec("UPDATE sessions SET updated_at = ? WHERE id = ?", now, sessionID)
	if err != nil {
		return fmt.Errorf("store: update updated_at after replace: %w", err)
	}

	return tx.Commit()
}

// List returns metadata for all sessions, ordered by most recently updated.
func (s *Store) List() ([]chat.SessionMeta, error) {
	rows, err := s.db.Query(`
		SELECT s.id, s.title, s.title_locked, s.created_at, s.updated_at, COUNT(m.id) as msg_count
		FROM sessions s
		LEFT JOIN messages m ON m.session_id = s.id
		GROUP BY s.id
		ORDER BY s.updated_at DESC
	`)
	if err != nil {
		return nil, fmt.Errorf("store: list: %w", err)
	}
	defer rows.Close()

	var result []chat.SessionMeta
	for rows.Next() {
		var meta chat.SessionMeta
		var titleLocked int
		var createdStr, updatedStr string
		if err := rows.Scan(&meta.ID, &meta.Title, &titleLocked, &createdStr, &updatedStr, &meta.MsgCount); err != nil {
			return nil, fmt.Errorf("store: scan meta: %w", err)
		}
		meta.TitleLocked = titleLocked != 0
		meta.CreatedAt, _ = time.Parse(time.RFC3339Nano, createdStr)
		meta.UpdatedAt, _ = time.Parse(time.RFC3339Nano, updatedStr)
		result = append(result, meta)
	}
	return result, rows.Err()
}

// MostRecent returns metadata for the most recently updated session,
// or (nil, nil) when no sessions exist.
func (s *Store) MostRecent() (*chat.SessionMeta, error) {
	all, err := s.List()
	if err != nil {
		return nil, err
	}
	if len(all) == 0 {
		return nil, nil
	}
	return &all[0], nil
}

// Delete removes a session and all its messages and summaries.
func (s *Store) Delete(id string) error {
	res, err := s.db.Exec("DELETE FROM sessions WHERE id = ?", id)
	if err != nil {
		return fmt.Errorf("store: delete: %w", err)
	}
	n, _ := res.RowsAffected()
	if n == 0 {
		return ErrSessionNotFound
	}
	return nil
}

// ExportJSON returns the full session as a JSON byte slice.
func (s *Store) ExportJSON(id string) ([]byte, error) {
	sess, err := s.Load(id)
	if err != nil {
		return nil, err
	}

	sum, err := s.LoadLatestSummary(id)
	if err != nil {
		return nil, err
	}

	type export struct {
		Session       *chat.Session `json:"session"`
		LatestSummary *Summary      `json:"latest_summary,omitempty"`
	}
	return json.MarshalIndent(export{Session: sess, LatestSummary: sum}, "", "  ")
}

// --- helpers ---------------------------------------------------------------

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func insertMessage(tx *sql.Tx, sessionID string, m chat.Message) error {
	_, err := insertMessageReturnID(tx, sessionID, m)
	return err
}

func insertMessageReturnID(tx *sql.Tx, sessionID string, m chat.Message) (int64, error) {
	res, err := tx.Exec(
		"INSERT INTO messages (session_id, role, content, sent_at) VALUES (?, ?, ?, ?)",
		sessionID, string(m.Role), m.Content, m.SentAt.Format(time.RFC3339Nano),
	)
	if err != nil {
		return 0, fmt.Errorf("store: insert message: %w", err)
	}
	id, err := res.LastInsertId()
	if err != nil {
		return 0, fmt.Errorf("store: last insert id: %w", err)
	}
	return id, nil
}
