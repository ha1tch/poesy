// Command poesy is a multi-session CLI chat client supporting Ollama,
// Anthropic, and OpenAI backends.
package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ha1tch/poesy/internal/commands"
	chatpkg "github.com/ha1tch/poesy/internal/chat"
	ctxpkg "github.com/ha1tch/poesy/internal/context"
	"github.com/ha1tch/poesy/internal/model"
	_ "github.com/ha1tch/poesy/internal/model/anthropic"
	_ "github.com/ha1tch/poesy/internal/model/openai"
	"github.com/ha1tch/poesy/internal/ollama"
	"github.com/ha1tch/poesy/internal/sessions"
	"github.com/ha1tch/poesy/internal/store"
	"github.com/ha1tch/poesy/internal/vision"
)

// --- Configuration ---------------------------------------------------------

const (
	defaultModel         = "llama3.2:1b"
	defaultVisionModel   = "thatdamai/moondream-1.8b:latest"
	defaultSystemPrompt  = "You are a helpful assistant."
	defaultDBName        = "poesy.db"
	defaultContextLimit  = 128000
	defaultTimeout       = 120 * time.Second
	defaultVisionTimeout = 120 * time.Second
)

type config struct {
	providerName string
	model        string
	visionModel  string
	ollamaURL    string
	dbPath       string
	systemPrompt string

	summaryProviderName string
	summaryModel        string

	chatTimeout   time.Duration
	visionTimeout time.Duration
}

func loadConfig() config {
	return config{
		providerName:        envOr("POESY_PROVIDER", "ollama"),
		model:               envOr("POESY_MODEL", ""),
		visionModel:         envOr("POESY_VISION_MODEL", defaultVisionModel),
		ollamaURL:           envOr("POESY_OLLAMA_URL", ollama.DefaultBaseURL),
		dbPath:              envOr("POESY_DB", defaultDBPath()),
		systemPrompt:        envOr("POESY_SYSTEM_PROMPT", defaultSystemPrompt),
		summaryProviderName: envOr("POESY_SUMMARY_PROVIDER", ""),
		summaryModel:        envOr("POESY_SUMMARY_MODEL", ""),
		chatTimeout:         envDuration("POESY_TIMEOUT", defaultTimeout),
		visionTimeout:       envDuration("POESY_VISION_TIMEOUT", defaultVisionTimeout),
	}
}

func effectiveModel(cfg config) string {
	if cfg.model != "" {
		return cfg.model
	}
	switch cfg.providerName {
	case "anthropic":
		return "claude-haiku-4-5"
	case "openai":
		return "gpt-4o-mini"
	default:
		return defaultModel
	}
}

func effectiveSummaryProvider(cfg config) string {
	if cfg.summaryProviderName != "" {
		return cfg.summaryProviderName
	}
	return cfg.providerName
}

func effectiveSummaryModel(cfg config) string {
	if cfg.summaryModel != "" {
		return cfg.summaryModel
	}
	sp := effectiveSummaryProvider(cfg)
	switch sp {
	case "anthropic":
		return "claude-haiku-4-5"
	case "openai":
		return "gpt-4o-mini"
	default:
		return effectiveModel(cfg)
	}
}

func defaultDBPath() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return defaultDBName
	}
	return filepath.Join(home, ".poesy", defaultDBName)
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func envDuration(key string, fallback time.Duration) time.Duration {
	v := os.Getenv(key)
	if v == "" {
		return fallback
	}
	d, err := time.ParseDuration(v)
	if err != nil {
		return fallback
	}
	return d
}

// --- ANSI colour helpers ---------------------------------------------------

const (
	reset = "\033[0m"
	grey  = "\033[90m"
	white = "\033[97m"
	dim   = "\033[2m"
	cyan  = "\033[96m"
)

func printUser(s string)   { fmt.Printf("%s# %s%s\n", grey, reset, s) }
func printInfo(s string)   { fmt.Printf("%s%s%s\n", dim, s, reset) }
func printErr(s string)    { fmt.Fprintf(os.Stderr, "error: %s\n", s) }
func printCmdOut(s string) { fmt.Printf("%s%s%s\n", cyan, s, reset) }

func printAssistantToken(tok string) {
	fmt.Printf("%s%s%s", white, tok, reset)
}

func printAssistantDone() {
	fmt.Printf("\n\n")
}

func printAssistant(s string) {
	fmt.Printf("\n%s%s%s\n\n", white, s, reset)
}

// --- Entry point -----------------------------------------------------------

func main() {
	if err := run(os.Args[1:]); err != nil {
		printErr(err.Error())
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		printUsage()
		return nil
	}

	cfg := loadConfig()

	switch args[0] {
	case "new":
		name := ""
		if len(args) >= 2 {
			name = strings.Join(args[1:], " ")
		}
		return cmdNew(cfg, name)

	case "resume":
		return cmdResume(cfg, args[1:])

	case "list":
		return cmdList(cfg)

	case "recent":
		return cmdRecent(cfg, args[1:])

	case "last":
		return cmdLast(cfg)

	case "delete":
		return cmdDelete(cfg, args[1:])

	case "export":
		return cmdExport(cfg, args[1:])

	case "rename":
		if len(args) < 3 {
			return fmt.Errorf("usage: poesy rename <name> <new title>")
		}
		return cmdRename(cfg, args[1], strings.Join(args[2:], " "))

	case "help", "--help", "-h":
		printUsage()
		return nil

	default:
		return fmt.Errorf("unknown command %q — run 'poesy help'", args[0])
	}
}

func printUsage() {
	fmt.Println(`poesy — CLI chat client (Ollama · Anthropic · OpenAI)

Usage:
  poesy new [title]          Start a new chat session (title optional)
  poesy resume [name]        Resume a session by name or ordinal number
  poesy last                 Resume the most recently used session
  poesy recent [n]           Pick from the n most recent sessions (default 10)
  poesy list                 List all sessions with ordinal numbers
  poesy delete [name]        Delete a session by name or ordinal number
  poesy export [name]        Print session as JSON
  poesy rename <name> <title>  Set a session's display title

Environment variables:
  POESY_PROVIDER         Backend: ollama (default), anthropic, openai
  POESY_MODEL            Model name (provider-specific; uses a default if unset)
  POESY_OLLAMA_URL       Ollama base URL         (default: http://localhost:11434)
  POESY_DB               Database path           (default: ~/.poesy/poesy.db)
  POESY_SYSTEM_PROMPT    System prompt content

  ANTHROPIC_API_KEY       Required when POESY_PROVIDER=anthropic
  OPENAI_API_KEY          Required when POESY_PROVIDER=openai

  POESY_SUMMARY_PROVIDER Provider for summarisation (default: same as POESY_PROVIDER)
  POESY_SUMMARY_MODEL    Model for summarisation    (default: same as POESY_MODEL)
  POESY_TIMEOUT          Chat/summary request timeout, e.g. "3m" (default: 120s)
  POESY_VISION_TIMEOUT   Vision request timeout, e.g. "3m"       (default: 120s)`)
}

// --- Commands --------------------------------------------------------------

// resolveSessionID resolves a name-or-ordinal argument against the live
// session list. If args is empty, it shows the list and prompts interactively.
func resolveSessionID(cfg config, args []string, action string) (string, *store.Store, error) {
	st, err := openStore(cfg.dbPath)
	if err != nil {
		return "", nil, err
	}

	if len(args) >= 1 && args[0] != "" {
		// Resolve ordinal if numeric, otherwise use as literal ID.
		all, listErr := st.List()
		if listErr != nil {
			st.Close()
			return "", nil, listErr
		}
		id := sessions.PickByOrdinal(strings.Join(args, " "), all)
		return id, st, nil
	}

	// No argument: show the interactive picker.
	all, listErr := st.List()
	if listErr != nil {
		st.Close()
		return "", nil, listErr
	}
	id := sessions.SelectSession(os.Stdin, os.Stdout, action, all)
	if id == "" {
		st.Close()
		return "", nil, nil // cancelled
	}
	return id, st, nil
}

func cmdNew(cfg config, name string) error {
	// If a name was supplied, sanitise it and treat it as the ID and locked title.
	// If no name was supplied, generate a timestamp ID and a provisional human title.
	var id, title string
	var locked bool

	st, err := openStore(cfg.dbPath)
	if err != nil {
		return err
	}
	defer st.Close()

	if name != "" {
		clean, errMsg := chatpkg.SanitiseTitle(name)
		if errMsg != "" {
			return fmt.Errorf("invalid session name: %s", errMsg)
		}
		id = clean
		title = clean
		locked = true
	} else {
		id = generateSessionID()
		// Generate a provisional title like "Monday Afternoon" or
		// "Second Wednesday Evening" based on how many sessions today
		// already share this weekday+period label.
		title = provisionalTitle(st)
	}

	sess := chatpkg.NewSession(id, cfg.systemPrompt)
	sess.Title = title
	sess.TitleLocked = locked

	if err := st.Create(sess); err != nil {
		if errors.Is(err, store.ErrSessionExists) {
			return fmt.Errorf("session %q already exists — use 'poesy resume %s'", id, id)
		}
		return err
	}

	printInfo(fmt.Sprintf("Created session: %s", sess.DisplayTitle()))
	return runSession(cfg, st, sess)
}

// provisionalTitle generates a "Monday Afternoon"-style title for a new
// unnamed session, avoiding collisions with sessions created on the same
// calendar day with the same weekday+period string.
func provisionalTitle(st *store.Store) string {
	now := time.Now()
	candidate := chatpkg.ProvisionalTitle(now, 0)

	all, err := st.List()
	if err != nil || len(all) == 0 {
		return candidate
	}

	// Count how many existing sessions share today's date and the same
	// weekday+period base (ignoring any ordinal prefix).
	todayStr := now.Local().Format("2006-01-02")
	base := now.Local().Weekday().String() // e.g. "Monday"
	period := chatpkg.TimeOfDay(now)        // e.g. "Afternoon"
	suffix := base + " " + period + " Session" // e.g. "Monday Afternoon Session"

	count := 0
	for _, s := range all {
		if s.CreatedAt.Local().Format("2006-01-02") != todayStr {
			continue
		}
		t := s.DisplayTitle()
		// Match titles that end with the same "Weekday Period" suffix,
		// which covers plain and ordinal forms.
		if len(t) >= len(suffix) && t[len(t)-len(suffix):] == suffix {
			count++
		}
	}

	return chatpkg.ProvisionalTitle(now, count)
}

// generateSessionID creates a unique fallback session ID when the user does
// not supply a name. The format is a compact timestamp; it is intentionally
// machine-readable, not pretty — the provisional human title comes in v0.0.8.
func generateSessionID() string {
	return time.Now().UTC().Format("20060102-150405")
}

func cmdResume(cfg config, args []string) error {
	id, st, err := resolveSessionID(cfg, args, "resume")
	if err != nil {
		return err
	}
	if id == "" {
		return nil // user cancelled
	}
	if st == nil {
		var openErr error
		st, openErr = openStore(cfg.dbPath)
		if openErr != nil {
			return openErr
		}
	}
	defer st.Close()

	sess, err := st.Load(id)
	if err != nil {
		if errors.Is(err, store.ErrSessionNotFound) {
			return fmt.Errorf("session %q not found — use 'poesy new' to create it", id)
		}
		return err
	}

	printInfo(fmt.Sprintf("Resumed session: %s (%d messages)", sess.DisplayTitle(), len(sess.Messages)))
	return runSession(cfg, st, sess)
}

func cmdList(cfg config) error {
	st, err := openStore(cfg.dbPath)
	if err != nil {
		return err
	}
	defer st.Close()

	all, err := st.List()
	if err != nil {
		return err
	}
	sessions.PrintList(os.Stdout, all)
	return nil
}

func cmdRecent(cfg config, args []string) error {
	limit := 10
	// Optional positional arg: number of sessions to show.
	if len(args) >= 1 && args[0] != "" {
		var n int
		if _, scanErr := fmt.Sscanf(args[0], "%d", &n); scanErr == nil && n > 0 {
			limit = n
		}
	}

	st, err := openStore(cfg.dbPath)
	if err != nil {
		return err
	}
	defer st.Close()

	all, err := st.List() // already sorted most-recent-first
	if err != nil {
		return err
	}
	if len(all) > limit {
		all = all[:limit]
	}

	id := sessions.SelectSession(os.Stdin, os.Stdout, "resume", all)
	if id == "" {
		return nil // cancelled
	}

	sess, err := st.Load(id)
	if err != nil {
		if errors.Is(err, store.ErrSessionNotFound) {
			return fmt.Errorf("session %q not found", id)
		}
		return err
	}

	printInfo(fmt.Sprintf("Resumed session: %s (%d messages)", sess.DisplayTitle(), len(sess.Messages)))
	return runSession(cfg, st, sess)
}

func cmdLast(cfg config) error {
	st, err := openStore(cfg.dbPath)
	if err != nil {
		return err
	}
	defer st.Close()

	meta, err := st.MostRecent()
	if err != nil {
		return err
	}
	if meta == nil {
		return fmt.Errorf("no sessions found — use 'poesy new' to create one")
	}

	sess, err := st.Load(meta.ID)
	if err != nil {
		return err
	}

	printInfo(fmt.Sprintf("Resumed session: %s (%d messages)", sess.DisplayTitle(), len(sess.Messages)))
	return runSession(cfg, st, sess)
}

func cmdDelete(cfg config, args []string) error {
	id, st, err := resolveSessionID(cfg, args, "delete")
	if err != nil {
		return err
	}
	if id == "" {
		printInfo("Cancelled.")
		return nil
	}
	if st == nil {
		st, err = openStore(cfg.dbPath)
		if err != nil {
			return err
		}
	}
	defer st.Close()

	fmt.Printf("Delete session %q? [y/N] ", id)
	var answer string
	fmt.Scanln(&answer)
	if strings.ToLower(strings.TrimSpace(answer)) != "y" {
		printInfo("Cancelled.")
		return nil
	}

	if err := st.Delete(id); err != nil {
		if errors.Is(err, store.ErrSessionNotFound) {
			return fmt.Errorf("session %q not found", id)
		}
		return err
	}
	printInfo(fmt.Sprintf("Deleted session: %s", id))
	return nil
}

func cmdExport(cfg config, args []string) error {
	id, st, err := resolveSessionID(cfg, args, "export")
	if err != nil {
		return err
	}
	if id == "" {
		return nil
	}
	if st == nil {
		st, err = openStore(cfg.dbPath)
		if err != nil {
			return err
		}
	}
	defer st.Close()

	data, err := st.ExportJSON(id)
	if err != nil {
		if errors.Is(err, store.ErrSessionNotFound) {
			return fmt.Errorf("session %q not found", id)
		}
		return err
	}
	fmt.Println(string(data))
	return nil
}

func cmdRename(cfg config, name, newTitle string) error {
	clean, errMsg := chatpkg.SanitiseTitle(newTitle)
	if errMsg != "" {
		return fmt.Errorf("invalid title: %s", errMsg)
	}

	st, err := openStore(cfg.dbPath)
	if err != nil {
		return err
	}
	defer st.Close()

	// Resolve ordinal if numeric.
	all, err := st.List()
	if err != nil {
		return err
	}
	id := sessions.PickByOrdinal(name, all)

	if err := st.Rename(id, clean); err != nil {
		if errors.Is(err, store.ErrSessionNotFound) {
			return fmt.Errorf("session %q not found", id)
		}
		return err
	}
	printInfo(fmt.Sprintf("Renamed session %q → %q", id, clean))
	return nil
}

// --- Session runner --------------------------------------------------------

type remoteProvider struct {
	provider     model.Provider
	ollamaClient *ollama.Client
}

func (r *remoteProvider) name() string {
	if r.provider != nil {
		return r.provider.Name()
	}
	return "ollama"
}

func (r *remoteProvider) chat(ctx context.Context, msgs []chatpkg.APIMessage) (string, error) {
	if r.provider != nil {
		return r.provider.Chat(ctx, msgs)
	}
	return r.ollamaClient.Chat(ctx, msgs)
}

func (r *remoteProvider) chatWithOptions(ctx context.Context, msgs []chatpkg.APIMessage, opts model.ChatOptions) (string, error) {
	if r.provider != nil {
		return r.provider.ChatWithOptions(ctx, msgs, opts)
	}
	return r.ollamaClient.ChatWithOptions(ctx, msgs, opts)
}

func (r *remoteProvider) streamChat(ctx context.Context, msgs []chatpkg.APIMessage, cb model.TokenCallback) (string, error) {
	if r.provider != nil {
		return r.provider.StreamChat(ctx, msgs, cb)
	}
	return r.ollamaClient.StreamChat(ctx, msgs, cb)
}

func buildProvider(cfg config, modelOverride string) (*remoteProvider, error) {
	modelName := modelOverride
	if modelName == "" {
		modelName = effectiveModel(cfg)
	}

	p, err := model.NewProvider(cfg.providerName, modelName, "")
	if err != nil {
		if errors.Is(err, model.ErrUseOllama) {
			client := ollama.New(modelName, ollama.WithBaseURL(cfg.ollamaURL))
			return &remoteProvider{ollamaClient: client}, nil
		}
		return nil, err
	}
	return &remoteProvider{provider: p}, nil
}

// readInput reads one logical message from the scanner, joining backslash-
// continued lines. Returns ("", false) on EOF.
func readInput(scanner *bufio.Scanner, promptContinuation func()) (string, bool) {
	var sb strings.Builder
	first := true
	for {
		if !first && promptContinuation != nil {
			promptContinuation()
		}
		first = false

		if !scanner.Scan() {
			if sb.Len() > 0 {
				return strings.TrimRight(sb.String(), "\n"), true
			}
			return "", false
		}

		line := scanner.Text()
		if strings.HasSuffix(line, "\\") {
			sb.WriteString(strings.TrimSuffix(line, "\\"))
			sb.WriteByte('\n')
			continue
		}

		sb.WriteString(line)
		return strings.TrimSpace(sb.String()), true
	}
}

// titleGenerator fires exactly once per session to generate an LLM-derived
// title, provided the title is not locked and enough content has accumulated.
type titleGenerator struct {
	once sync.Once
}

// titleGenerationThreshold is the minimum number of estimated tokens of user
// content required before triggering background title generation.
// 200 tokens gives the conversation enough substance to extract meaningful
// intent — a greeting or brief exchange won't fire it prematurely.
const titleGenerationThreshold = 200

// maybeGenerate checks whether the 200-token threshold has been reached and,
// if so, triggers background title generation exactly once.
// It is safe to call on every turn; the sync.Once ensures it fires only once.
func (tg *titleGenerator) maybeGenerate(
	sumRP *remoteProvider,
	timeout time.Duration,
	st *store.Store,
	sess *chatpkg.Session,
) {
	if sess.TitleLocked {
		return
	}

	// Accumulate estimated token count of user messages only.
	// We measure user content because that's where intent lives.
	userTokens := 0
	for _, m := range sess.Messages {
		if m.Role == chatpkg.RoleUser {
			userTokens += estimateTokens(m.Content)
		}
	}
	if userTokens < titleGenerationThreshold {
		return
	}

	tg.once.Do(func() {
		// Snapshot the messages we'll send — avoids a data race if the
		// session grows while the goroutine is running.
		snapshot := make([]chatpkg.Message, len(sess.Messages))
		copy(snapshot, sess.Messages)

		go func() {
			title, err := generateTitle(sumRP, timeout, snapshot)
			if err != nil {
				// Silent failure — provisional title stays.
				return
			}
			if title == "" {
				return
			}
			// Only apply if the user hasn't locked the title in the meantime.
			if sess.TitleLocked {
				return
			}
			sess.Title = title
			// Persist with locked=false so /title can still override it.
			_ = st.SetTitle(sess.ID, title, false)
		}()
	})
}

// estimateTokens returns a fast character-based token estimate (chars / 3.5).
func estimateTokens(s string) int {
	if len(s) == 0 {
		return 0
	}
	return int(float64(len(s))/3.5) + 1
}

// generateTitle calls the summarisation provider to derive a short noun-phrase
// title from the conversation history.
//
// The prompt steers the model toward 6-word output (~8–10 tokens) for typical
// topics, with up to 10 words (~13–15 tokens) for genuinely complex subjects.
// max_tokens=20 is the hard API ceiling — generous enough to never truncate a
// legitimate title, tight enough to prevent the model producing a sentence.
func generateTitle(rp *remoteProvider, timeout time.Duration, msgs []chatpkg.Message) (string, error) {
	// Build a compact excerpt of the full conversation for the model to read.
	// We include all user and assistant turns collected so far — this is what
	// gives the model the "200 tokens of context" we waited to accumulate.
	var excerpt strings.Builder
	for _, m := range msgs {
		switch m.Role {
		case chatpkg.RoleUser:
			excerpt.WriteString("User: ")
			excerpt.WriteString(m.Content)
			excerpt.WriteString("\n\n")
		case chatpkg.RoleAssistant:
			excerpt.WriteString("Assistant: ")
			excerpt.WriteString(m.Content)
			excerpt.WriteString("\n\n")
		}
	}
	if excerpt.Len() == 0 {
		return "", nil
	}

	prompt := []chatpkg.APIMessage{
		{
			Role: "system",
			Content: "You generate concise chat session titles. " +
				"Given a conversation excerpt, reply with ONLY a title: " +
				"a noun phrase in title case, no punctuation at the end. " +
				"Aim for 6 words or fewer. " +
				"For unusually complex or compound topics, up to 10 words is acceptable. " +
				"Do not explain. Do not add quotes. Output the title and nothing else.",
		},
		{
			Role:    "user",
			Content: excerpt.String(),
		},
	}

	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	raw, err := rp.chatWithOptions(ctx, prompt, model.ChatOptions{MaxTokens: 20})
	if err != nil {
		return "", err
	}

	// Sanitise model output — strip surrounding quotes, trim whitespace.
	title := strings.TrimSpace(raw)
	title = strings.Trim(title, `"'`)
	title = strings.TrimSpace(title)

	clean, errMsg := chatpkg.SanitiseTitle(title)
	if errMsg != "" {
		return "", nil // unparseable — keep provisional title
	}
	return clean, nil
}

func runSession(cfg config, st *store.Store, sess *chatpkg.Session) error {
	currentModel := effectiveModel(cfg)
	rp, err := buildProvider(cfg, currentModel)
	if err != nil {
		return err
	}
	printInfo(fmt.Sprintf("Provider: %s  Model: %s", rp.name(), currentModel))

	sumRP, err := buildProvider(
		config{providerName: effectiveSummaryProvider(cfg)},
		effectiveSummaryModel(cfg),
	)
	if err != nil {
		printInfo(fmt.Sprintf("Warning: could not build summary provider (%s). Falling back to chat provider.", err))
		sumRP = rp
	} else {
		sumModel := effectiveSummaryModel(cfg)
		if sumModel != currentModel || effectiveSummaryProvider(cfg) != cfg.providerName {
			printInfo(fmt.Sprintf("Summary provider: %s  Model: %s", sumRP.name(), sumModel))
		}
	}

	visionClient := vision.NewClient(cfg.ollamaURL, cfg.visionModel)

	contextLimit := defaultContextLimit
	if rp.ollamaClient != nil {
		infoCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		mi, infoErr := rp.ollamaClient.GetModelInfo(infoCtx)
		cancel()
		if infoErr != nil {
			printInfo(fmt.Sprintf("Warning: could not retrieve model info (%s). Using default context limit %d.", infoErr, contextLimit))
		} else if mi.ContextLength > 0 {
			contextLimit = mi.ContextLength
			printInfo(fmt.Sprintf("Model context: %d tokens", contextLimit))
		}
	}

	mgr := ctxpkg.NewManager(ctxpkg.WindowConfig{
		ContextLimit:    contextLimit,
		SafetyMargin:    ctxpkg.DefaultSafetyMargin,
		RecentExchanges: ctxpkg.DefaultRecentExchanges,
	})

	printInfo("Type your message. Enter 'exit' or press Ctrl+C to quit.")
	printInfo("End a line with \\ to continue on the next line (shell-style).")
	printInfo("Attach an image: end your input with an image path, or use  # file: /path/to/image.jpg")
	printInfo("Slash commands: /help for a list.\n")

	var titleGen titleGenerator

	cmdCtx := &commands.Context{
		SessionName:  sess.ID,
		ProviderName: rp.name(),
		ModelName:    currentModel,
		Session:      sess,
		ExportJSON:   func() ([]byte, error) { return st.ExportJSON(sess.ID) },
	}

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for {
		fmt.Printf("%s> %s", grey, reset)

		input, ok := readInput(scanner, func() { fmt.Printf("%s> %s", grey, reset) })
		if !ok {
			break
		}
		if input == "" {
			continue
		}
		if input == "exit" || input == "quit" {
			printInfo("Session saved.")
			break
		}

		// --- Slash command dispatch ----------------------------------------
		if result, isCmd := commands.Dispatch(cmdCtx, input); isCmd {
			if result.Output != "" {
				printCmdOut(result.Output)
			}
			switch result.Action {
			case commands.ActionModelChanged:
				currentModel = result.NewModel
				newRP, rpErr := buildProvider(cfg, currentModel)
				if rpErr != nil {
					printErr(fmt.Sprintf("failed to switch model: %s", rpErr))
				} else {
					rp = newRP
					cmdCtx.ModelName = currentModel
					cmdCtx.ProviderName = rp.name()
					printInfo(fmt.Sprintf("Provider: %s  Model: %s", rp.name(), currentModel))
				}
			case commands.ActionTitleChanged:
				if storeErr := st.SetTitle(sess.ID, result.NewTitle, true); storeErr != nil {
					printErr(fmt.Sprintf("failed to persist title: %s", storeErr))
				}
			case commands.ActionClearHistory:
				if storeErr := st.ReplaceMessages(sess.ID, result.Messages); storeErr != nil {
					printErr(fmt.Sprintf("failed to persist cleared history: %s", storeErr))
				}
			case commands.ActionQuit:
				printInfo("Session saved.")
				return nil
			}
			continue
		}

		// --- Image detection -----------------------------------------------
		imgInput, parseErr := vision.ParseDirective(input)
		if parseErr != nil {
			printErr(parseErr.Error())
			continue
		}
		if imgInput == nil {
			var detectErr error
			imgInput, detectErr = vision.DetectImplicitImage(input)
			if detectErr != nil {
				printErr(fmt.Sprintf("vision: %s", detectErr))
				continue
			}
		}
		if imgInput != nil {
			handleImageInput(cfg, st, sess, visionClient, *imgInput)
			continue
		}

		// --- Normal chat turn ----------------------------------------------
		sess.AddMessage(chatpkg.RoleUser, input)
		if _, err := st.AppendMessage(sess.ID, sess.Messages[len(sess.Messages)-1]); err != nil {
			printErr(fmt.Sprintf("failed to persist user message: %s", err))
			sess.Messages = sess.Messages[:len(sess.Messages)-1]
			continue
		}

		reply, ok := chatRound(rp, sumRP, cfg, mgr, st, sess)
		if !ok {
			sess.Messages = sess.Messages[:len(sess.Messages)-1]
			continue
		}

		printAssistantDone()

		sess.AddMessage(chatpkg.RoleAssistant, reply)
		if _, err := st.AppendMessage(sess.ID, sess.Messages[len(sess.Messages)-1]); err != nil {
			printErr(fmt.Sprintf("failed to persist assistant message: %s", err))
		}

		titleGen.maybeGenerate(sumRP, cfg.chatTimeout, st, sess)
	}

	if err := scanner.Err(); err != nil {
		return fmt.Errorf("input error: %w", err)
	}
	return nil
}

func handleImageInput(
	cfg config,
	st *store.Store,
	sess *chatpkg.Session,
	vc *vision.Client,
	img vision.ImageInput,
) {
	filename := filepath.Base(img.Path)
	printInfo(fmt.Sprintf("Sending %s to %s...", filename, cfg.visionModel))

	ctx, cancel := context.WithTimeout(context.Background(), cfg.visionTimeout)
	defer cancel()

	description, err := vc.Describe(ctx, img)
	if err != nil {
		printErr(fmt.Sprintf("vision: %s", err))
		return
	}

	printAssistant(description)

	userContent := fmt.Sprintf("[Image: %s]", filename)
	if img.Question != "" {
		userContent += " " + img.Question
	}

	sess.AddMessage(chatpkg.RoleUser, userContent)
	if _, err := st.AppendMessage(sess.ID, sess.Messages[len(sess.Messages)-1]); err != nil {
		printErr(fmt.Sprintf("failed to persist image user message: %s", err))
	}

	sess.AddMessage(chatpkg.RoleAssistant, description)
	if _, err := st.AppendMessage(sess.ID, sess.Messages[len(sess.Messages)-1]); err != nil {
		printErr(fmt.Sprintf("failed to persist vision response: %s", err))
	}
}

func chatRound(
	rp *remoteProvider,
	sumRP *remoteProvider,
	cfg config,
	mgr *ctxpkg.Manager,
	st *store.Store,
	sess *chatpkg.Session,
) (string, bool) {
	latestSum, err := st.LoadLatestSummary(sess.ID)
	if err != nil {
		printErr(fmt.Sprintf("failed to load summary checkpoint: %s", err))
		return "", false
	}

	var checkpointSeq int64
	if latestSum != nil {
		checkpointSeq = latestSum.CheckpointSeq
	}

	tailMsgs, err := st.MessagesAfter(sess.ID, checkpointSeq)
	if err != nil {
		printErr(fmt.Sprintf("failed to load message tail: %s", err))
		return "", false
	}

	window := buildAPIWindow(sess, latestSum, tailMsgs)

	const maxSummarisationRounds = 20
	for rounds := 0; rounds < maxSummarisationRounds; rounds++ {
		trimResult := mgr.Trim(window)
		if !trimResult.NeedsSummarisation {
			window = trimResult.Messages
			break
		}

		summaryText, err := summarise(sumRP, cfg.chatTimeout, trimResult.ToSummarise)
		if err != nil {
			printInfo(fmt.Sprintf("Warning: summarisation failed (%s). Proceeding without compression.", err))
			window = trimResult.Messages
			break
		}

		newCheckpoint, err := st.LastMessageID(sess.ID)
		if err != nil {
			printErr(fmt.Sprintf("failed to determine summary checkpoint: %s", err))
			window = trimResult.Messages
			break
		}

		if err := st.AppendSummary(sess.ID, newCheckpoint, summaryText); err != nil {
			printErr(fmt.Sprintf("failed to persist summary: %s", err))
			window = ctxpkg.InjectSummary(trimResult.Messages, summaryText)
			break
		}

		printInfo("(conversation compressed — full history preserved on disk)")

		newSum := &store.Summary{CheckpointSeq: newCheckpoint, Text: summaryText}
		tailMsgs, err = st.MessagesAfter(sess.ID, newCheckpoint)
		if err != nil {
			printErr(fmt.Sprintf("failed to reload tail after summarisation: %s", err))
			window = ctxpkg.InjectSummary(trimResult.Messages, summaryText)
			break
		}
		window = buildAPIWindow(sess, newSum, tailMsgs)
	}

	reqCtx, cancelReq := context.WithTimeout(context.Background(), cfg.chatTimeout)
	defer cancelReq()

	fmt.Printf("\n%s", white)

	reply, err := rp.streamChat(reqCtx, window, func(tok string) bool {
		printAssistantToken(tok)
		return true
	})
	fmt.Print(reset)

	if err != nil {
		fmt.Println()
		var connErr ollama.ErrConnection
		var ctxErr ollama.ErrContextExceeded
		switch {
		case errors.As(err, &connErr):
			printErr("cannot reach Ollama — is it running?")
		case errors.As(err, &ctxErr):
			printErr("context window exceeded even after trimming — try a model with a larger context")
		default:
			printErr(err.Error())
		}
		return "", false
	}

	return reply, true
}

func summarise(rp *remoteProvider, timeout time.Duration, msgs []chatpkg.APIMessage) (string, error) {
	prompt := []chatpkg.APIMessage{
		{
			Role:    "system",
			Content: "Summarise the following conversation concisely, preserving all key facts, decisions, and context.",
		},
		{
			Role:    "user",
			Content: formatForSummarisation(msgs),
		},
	}

	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	return rp.chat(ctx, prompt)
}

func formatForSummarisation(msgs []chatpkg.APIMessage) string {
	var sb strings.Builder
	for _, m := range msgs {
		sb.WriteString(strings.ToUpper(m.Role))
		sb.WriteString(": ")
		sb.WriteString(m.Content)
		sb.WriteString("\n\n")
	}
	return sb.String()
}

func buildAPIWindow(
	sess *chatpkg.Session,
	latestSum *store.Summary,
	tailMsgs []chatpkg.Message,
) []chatpkg.APIMessage {
	var window []chatpkg.APIMessage
	if len(sess.Messages) > 0 {
		window = append(window, sess.Messages[0].ToAPI())
	}

	if latestSum != nil && latestSum.Text != "" {
		window = ctxpkg.InjectSummary(window, latestSum.Text)
	}

	for _, m := range tailMsgs {
		window = append(window, m.ToAPI())
	}

	return window
}

func openStore(path string) (*store.Store, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return nil, fmt.Errorf("cannot create data directory: %w", err)
	}
	return store.Open(path)
}
