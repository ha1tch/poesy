// Package sessions provides helpers for displaying and selecting sessions
// interactively. It is shared by the CLI list/resume/delete/export subcommands
// and by any future in-session picker (e.g. /switch).
package sessions

import (
	"bufio"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/ha1tch/poesy/internal/chat"
)

const (
	reset = "\033[0m"
	dim   = "\033[2m"
	cyan  = "\033[96m"
)

// PrintList writes a numbered session table to w.
// Each row is prefixed with a 1-based ordinal so the user can refer to a
// session by number instead of by its full name.
func PrintList(w io.Writer, sessions []chat.SessionMeta) {
	if len(sessions) == 0 {
		fmt.Fprintln(w, dim+"No sessions found."+reset)
		return
	}
	fmt.Fprintf(w, "%s%-4s  %-28s  %-8s  %s%s\n",
		dim, "#", "Title / ID", "Messages", "Last updated", reset)
	fmt.Fprintln(w, dim+strings.Repeat("-", 62)+reset)
	for i, s := range sessions {
		title := s.DisplayTitle()
		if len([]rune(title)) > 28 {
			title = string([]rune(title)[:25]) + "..."
		}
		fmt.Fprintf(w, "%s%4d%s  %-28s  %-8d  %s\n",
			cyan, i+1, reset,
			title,
			s.MsgCount,
			s.UpdatedAt.Local().Format("2006-01-02 15:04"),
		)
	}
}

// PickByOrdinal resolves a user-supplied token to a session ID.
// If the token is a valid integer in [1, len(sessions)], the corresponding
// session's ID is returned. Otherwise the token is treated as a literal session
// ID and returned unchanged. This lets callers accept both numeric and
// name-based input without extra logic.
func PickByOrdinal(token string, sessions []chat.SessionMeta) string {
	n, err := strconv.Atoi(strings.TrimSpace(token))
	if err != nil || n < 1 || n > len(sessions) {
		return token
	}
	return sessions[n-1].ID
}

// SelectSession shows the session list and prompts the user to pick one by
// ordinal or name. It reads from r and writes to w. Returns the selected
// session ID, or "" if the user cancelled (empty input / EOF).
//
// action is a verb shown in the prompt, e.g. "resume" or "delete".
func SelectSession(r io.Reader, w io.Writer, action string, sessions []chat.SessionMeta) string {
	PrintList(w, sessions)
	if len(sessions) == 0 {
		return ""
	}
	fmt.Fprintf(w, "\nEnter number or name to %s (or press Enter to cancel): ", action)

	scanner := bufio.NewScanner(r)
	if !scanner.Scan() {
		return ""
	}
	token := strings.TrimSpace(scanner.Text())
	if token == "" {
		return ""
	}
	return PickByOrdinal(token, sessions)
}
