package chat_test

import (
	"testing"
	"time"

	"github.com/ha1tch/poesy/internal/chat"
)

func makeTime(hour int) time.Time {
	// Wednesday, fixed date, local = UTC for tests.
	return time.Date(2025, 1, 8, hour, 0, 0, 0, time.UTC) // Wednesday
}

func TestTimeOfDay(t *testing.T) {
	cases := []struct {
		hour int
		want string
	}{
		{4, "Night"},
		{5, "Morning"},
		{11, "Morning"},
		{12, "Afternoon"},
		{16, "Afternoon"},
		{17, "Evening"},
		{21, "Evening"},
		{22, "Night"},
		{23, "Night"},
		{0, "Night"},
	}
	for _, c := range cases {
		got := chat.TimeOfDay(makeTime(c.hour))
		if got != c.want {
			t.Errorf("hour=%d: got %q, want %q", c.hour, got, c.want)
		}
	}
}

func TestProvisionalTitle_First(t *testing.T) {
	at := makeTime(14) // Wednesday afternoon
	got := chat.ProvisionalTitle(at, 0)
	want := "Wednesday Afternoon Session"
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestProvisionalTitle_Second(t *testing.T) {
	at := makeTime(19) // Wednesday evening
	got := chat.ProvisionalTitle(at, 1)
	want := "Second Wednesday Evening Session"
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestProvisionalTitle_Third(t *testing.T) {
	at := makeTime(8) // Wednesday morning
	got := chat.ProvisionalTitle(at, 2)
	want := "Third Wednesday Morning Session"
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestProvisionalTitle_HighOrdinal(t *testing.T) {
	at := makeTime(3) // Wednesday night
	got := chat.ProvisionalTitle(at, 5)
	want := "6th Wednesday Night Session"
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}
