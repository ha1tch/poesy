# poesy

A multi-session multi-agent CLI chat client with dynamic context management supporting Ollama, Anthropic, and OpenAI backends.

Conversations are persisted via [xolu](https://github.com/ha1tch/xolu), which means full history survives across sessions — including automatic context compression for long conversations. Sessions are created, resumed, listed, deleted, renamed, and exported entirely from the command line.

**[Poesy](https://github.com/ha1tch/poesy)** is the first concrete attempt to build a [POEM](https://github.com/ha1tch/POEM)-class system — the implementation against which these principles are tested, refined, and grounded. Where POEM asks what such a system must be, Poesy asks what it takes to build one. Any gap between what the architecture describes and what Poesy does today is not a failure. It is the frontier.

## Requirements

- Go 1.22 or later
- A running [xolu](https://github.com/ha1tch/xolu) server (set `POESY_XOLU_URL`)
- At least one of: Ollama (local), an Anthropic API key, or an OpenAI API key

## Installation

```bash
git clone https://github.com/ha1tch/poesy
cd poesy
go build -o poesy ./cmd/poesy
```

## Usage

```
poesy new [title]            Start a new chat session (title optional)
poesy resume [name]          Resume a session by name or ordinal number
poesy last                   Resume the most recently used session
poesy recent [n]             Pick from the n most recent sessions (default 10)
poesy list                   List all sessions with ordinal numbers
poesy delete [name]          Delete a session by name or ordinal number
poesy export [name]          Print session as JSON
poesy rename <name> <title>  Set a session's display title
```

Sessions can be referenced by ordinal number (as shown by `list`) or by their full name, wherever a name argument is accepted. If no name is given to `resume`, `delete`, or `export`, an interactive picker is shown.

## Configuration

All configuration is via environment variables.

### Core

| Variable | Default | Description |
|---|---|---|
| `POESY_PROVIDER` | `ollama` | Backend to use: `ollama`, `anthropic`, or `openai` |
| `POESY_MODEL` | *(provider default)* | Model identifier (provider-specific) |
| `POESY_OLLAMA_URL` | `http://localhost:11434` | Ollama server base URL |
| `POESY_SYSTEM_PROMPT` | `You are a helpful assistant.` | System prompt for new sessions |
| `POESY_TIMEOUT` | `120s` | Chat and summarisation request timeout (e.g. `3m`) |
| `POESY_VISION_TIMEOUT` | `120s` | Vision request timeout |

### Persistence

| Variable | Required | Description |
|---|---|---|
| `POESY_XOLU_URL` | yes | xolu server URL (e.g. `http://localhost:9090`) |
| `POESY_XOLU_TENANT` | no | Tenant identifier; omit for single-tenant mode |

### Provider credentials

| Variable | When required |
|---|---|
| `ANTHROPIC_API_KEY` | `POESY_PROVIDER=anthropic` |
| `OPENAI_API_KEY` | `POESY_PROVIDER=openai` |
| `ANTHROPIC_BASE_URL` | Optional — overrides the Anthropic API base URL |

### Summarisation

By default the main provider and model are used for context summarisation. These variables allow a separate, cheaper model to handle summarisation independently:

| Variable | Description |
|---|---|
| `POESY_SUMMARY_PROVIDER` | Provider for summarisation (default: `POESY_PROVIDER`) |
| `POESY_SUMMARY_MODEL` | Model for summarisation (default: `POESY_MODEL`) |

This is useful when using a large context model for chat but wanting a smaller, faster model (e.g. `claude-haiku-4-5`) to compress history.

## Provider defaults

When `POESY_MODEL` is not set, poesy selects a sensible default per provider:

| Provider | Default model |
|---|---|
| `ollama` | `llama3.2:1b` |
| `anthropic` | `claude-haiku-4-5` |
| `openai` | `gpt-4o-mini` |

## In-session commands

Slash commands are available at the chat prompt:

| Command | Description |
|---|---|
| `/help` | List all commands |
| `/model [name]` | Show active model, or switch to a different one |
| `/system [prompt]` | Show system prompt, or replace it |
| `/title [title]` | Show session title, or set it (disables auto-title) |
| `/clear` | Clear conversation history (keeps system prompt) |
| `/history` | Print the conversation so far |
| `/export` | Print session JSON to stdout |
| `/info` | Show session name, provider, model, and message count |

## Multi-line input

End any line with `\` to continue on the next line (shell-style):

```
Tell me about the history of jazz \
and how it influenced modern music.
```

## Image input (vision)

Images are handled via Ollama multimodal models (default: `thatdamai/moondream-1.8b:latest`).

Two input styles are supported:

```
# file: /path/to/image.jpg
# file: /path/to/image.jpg what is in the background?
```

Or implicitly — end your message with a path to an existing image file:

```
What breed is this dog?
~/photos/rex.jpg
```

Supported formats: JPEG, PNG, GIF, WebP, BMP.

Override the vision model with `POESY_VISION_MODEL`.

## Context window management

poesy automatically manages long conversations. When a session grows beyond the model's context limit, older messages are summarised by the LLM and the summary is injected back into the window. The full conversation is always preserved on disk; only the in-flight API window is compressed.

Parameters used for Ollama are queried from the model itself at session start. For Anthropic and OpenAI a default of 128,000 tokens is assumed. A safety margin of 8,000 tokens is reserved for the model's response.

## Session titles

When a session is created without a title, a provisional name is generated from the day and time of day (e.g. `Monday Afternoon Session`). Once the conversation accumulates enough content (~200 tokens of user messages), a title is generated in the background by the LLM and stored automatically. Titles set manually with `poesy rename` or `/title` are locked and will not be overwritten.

## Architecture

```
cmd/poesy/         Entry point, REPL, session orchestration
internal/
  chat/            Session model, message types, title utilities
  commands/        Slash-command parsing and dispatch
  context/         Token estimation and context window trimming
  model/           Provider interface and registration
  model/anthropic/ Anthropic Messages API client (streaming)
  model/openai/    OpenAI Chat Completions client (streaming)
  ollama/          Ollama HTTP client (chat + vision)
  sessions/        Interactive session picker and list display
  store/           Persistence interface and xolu HTTP backend
  vision/          Image input parsing and Ollama multimodal client
```

Provider backends register themselves via `init()` functions, so `main.go` imports them as blank imports (`_ "..."`) and never depends on their concrete types.

## License

Copyright (c) 2026 haitch  
Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
