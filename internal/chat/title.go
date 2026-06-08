package chat

import (
	"fmt"
	"time"
)

// TimeOfDay returns a human-readable time-of-day label for a given time.
// Periods: Morning (05–11), Afternoon (12–16), Evening (17–21), Night (22–04).
func TimeOfDay(t time.Time) string {
	h := t.Local().Hour()
	switch {
	case h >= 5 && h < 12:
		return "Morning"
	case h >= 12 && h < 17:
		return "Afternoon"
	case h >= 17 && h < 22:
		return "Evening"
	default:
		return "Night"
	}
}

// ordinalPrefix returns the ordinal adjective for a 1-based count:
// 1 → "", 2 → "Second", 3 → "Third", etc.
// An empty string means no prefix (i.e. the first occurrence).
func ordinalPrefix(n int) string {
	switch n {
	case 1:
		return ""
	case 2:
		return "Second "
	case 3:
		return "Third "
	case 4:
		return "Fourth "
	case 5:
		return "Fifth "
	default:
		return fmt.Sprintf("%dth ", n)
	}
}

// ProvisionalTitle generates a human-readable provisional session title from
// the creation time and a count of existing sessions that share the same
// weekday+period combination on the same calendar day.
//
// Examples:
//   - Monday Afternoon          (first session that Monday afternoon)
//   - Second Wednesday Evening  (second session that Wednesday evening)
//   - Third Thursday Morning    (third session that Thursday morning)
//
// existing is the number of sessions that already have this same
// day+period combination today — so the first session passes 0,
// the second passes 1, etc.
func ProvisionalTitle(at time.Time, existing int) string {
	day := at.Local().Weekday().String() // "Monday", "Tuesday", …
	period := TimeOfDay(at)
	prefix := ordinalPrefix(existing + 1)
	return fmt.Sprintf("%s%s %s Session", prefix, day, period)
}
