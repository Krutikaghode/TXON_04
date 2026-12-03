# TXON_04 – Rule-Based AI Assistant with Basic Utilities

**UtilBot** is an interactive Python chatbot that answers questions and calls simple helper functions when a question needs one. It runs as a **terminal chat** (`utilbot`) or a **Streamlit chat app** (`utilbot-app`), keeps the **recent messages in a list** as its memory, and prints a **status line every time it calls a helper**.

![The Streamlit chat calling the calculator, weather and unit helpers](docs/screenshot.png)

The helper functions:

| Helper | What it does | Example |
|---|---|---|
| `calculator` | Safe arithmetic: parses the expression into a syntax tree and only evaluates numbers, operators and math functions. **No `eval`.** | `what is 12 * (3 + 4)?`, `15% of 80`, `sqrt(2) * pi` |
| `get_weather` | Mock weather lookup. Fixed values for well-known cities, stable made-up values for others. No network call. | `weather in Paris`, `is it raining in London?` |
| `get_time` | Current date, time and weekday in a city or time zone, or locally | `what time is it in Tokyo?`, `what's the date?` |
| `convert_units` | Length, mass, volume, speed, time, data size and temperature | `convert 5 km to miles`, `100 F to C` |

Replies come from one of four engines:

| Provider | Flag | Key | How it decides to call a helper | Default model |
|---|---|---|---|---|
| Hugging Face Inference Providers (free monthly credit, default) | `-p huggingface` | `HF_TOKEN` | Model function calling | `openai/gpt-oss-20b` |
| OpenAI | `-p openai` | `OPENAI_API_KEY` | Model function calling | `gpt-4o-mini` |
| Local model on your computer (no token, no cost) | `-p local` | none | Model function calling | `Qwen/Qwen2.5-1.5B-Instruct` |
| Rule-based | `-p rules` | none | Regular expressions and keywords | none |

The rule-based engine is also the **fallback**: if the chosen provider has no key, or a request fails (no credit left, network down), the message is answered by the rules instead and a `[note]` line says so.

## Example

```text
$ utilbot -p rules
UtilBot is ready, using Rule-based (no key). Type /help for ideas, /quit to leave.
You: Hi, my name is Krutika
Bot: Nice to meet you, Krutika! I'll remember your name while we chat.
You: What is 12 * (3 + 4) - 5?
  [tool] Calling calculator(expression='12 * (3 + 4) - 5')
  [tool] calculator returned: 12 * (3 + 4) - 5 = 79 (0 ms)
Bot: 12 * (3 + 4) - 5 = 79
You: What's the weather in Pune?
  [tool] Calling get_weather(city='Pune')
  [tool] get_weather returned: Pune: 29°C, sunny, humidity 45%, wind 10 km/h (mock data) (0 ms)
Bot: Pune: 29°C, sunny, humidity 45%, wind 10 km/h (mock data)
You: And in London?
  [tool] Calling get_weather(city='London')
  [tool] get_weather returned: London: 11°C, light rain, humidity 82%, wind 18 km/h (mock data) (0 ms)
Bot: London: 11°C, light rain, humidity 82%, wind 18 km/h (mock data)
You: What's my name?
Bot: Your name is Krutika.
```

With a model provider the status lines are the same, and the model writes the answer around the helper's result:

```text
$ utilbot
You: How much is 18% tip on a 2,450 rupee bill, and what's that in dollars at 0.012?
  [tool] Calling calculator(expression='2450 * 0.18')
  [tool] calculator returned: 2450 * 0.18 = 441 (0 ms)
  [tool] Calling calculator(expression='441 * 0.012')
  [tool] calculator returned: 441 * 0.012 = 5.292 (0 ms)
Bot: An 18% tip on 2,450 rupees is 441 rupees, which is about 5.29 dollars at 0.012.
```

_Illustrative output: the model's wording varies between models and runs._

## Setup

Requires Python 3.10 or newer. CI tests 3.10 to 3.13. If `pip` later can't find a `torch` build for your Python version (only needed for local mode), create the virtual environment with Python 3.12 instead, for example `python3.12 -m venv .venv`.

```bash
git clone https://github.com/Krutikaghode/TXON_04.git
cd TXON_04
python3 -m venv .venv            # Windows: python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,local]"    # the app, the local model and the test tools
# or only the app (rules, Hugging Face and OpenAI): pip install -e .
cp .env.example .env
```

The virtual environment is only active in the terminal where you activated it. In every new terminal, `cd` into the project folder and run `source .venv/bin/activate` again before using `utilbot` or `utilbot-app`.

Check that the install works. This needs no key and downloads nothing:

```bash
utilbot -p rules --demo
```

It runs a short scripted conversation that calls every helper, uses the memory ("And in London?", "What's my name?") and prints a status line for each helper call.

### API keys

You only need a key for the provider you use. The rule-based engine and local mode need no key and no `.env` at all.

Put the key for your provider in `.env`:

- **Hugging Face:** go to <https://huggingface.co/settings/tokens>, click **Create new token**, choose **Fine-grained**, tick **Make calls to Inference Providers**, and set the token as `HF_TOKEN`. A plain **Read** token is not enough and fails with `403 Forbidden`.
- **OpenAI:** create a key at <https://platform.openai.com/api-keys> and set `OPENAI_API_KEY`.

`.env` is in `.gitignore`, so your keys stay on your machine. To make another provider the default, set `UTILBOT_PROVIDER` in `.env` (for example `UTILBOT_PROVIDER=local`). After changing `.env`, restart the web app.

### Local mode (no token)

If you don't want to use a token, or your free Hugging Face credit is used up, run a small chat model with function calling on your own computer:

```bash
pip install -e ".[local]"        # adds transformers and torch
utilbot -p local
```

- The first run downloads `Qwen/Qwen2.5-1.5B-Instruct` (about 3 GB) into the Hugging Face cache. After that it works offline.
- If the download stops (slow or dropped connection), run the same command again: finished files are kept and it continues where it stopped. Setting `HF_TOKEN` in `.env` gives faster downloads; any token works, a Read token is enough.
- On Apple Silicon Macs it uses the GPU (`mps`) automatically. Otherwise it uses the CPU, or CUDA if you have it.
- For a smaller, faster model use `-m Qwen/Qwen2.5-0.5B-Instruct` (about 1 GB). It calls helpers less reliably. For better answers try `-m Qwen/Qwen2.5-3B-Instruct` (slower). You can also set `LOCAL_MODEL` in `.env`.
- Small local models sometimes skip a helper or answer loosely. The status lines show exactly which helpers were called.

## Usage

### Terminal chat

```bash
utilbot                          # Hugging Face (rules if HF_TOKEN is not set)
utilbot -p openai                # OpenAI
utilbot -p local                 # model on your computer
utilbot -p rules                 # no model at all

utilbot -q "convert 72 F to C"   # one question, then exit
utilbot --memory 5               # remember only the last 5 exchanges
utilbot -p huggingface -m Qwen/Qwen2.5-72B-Instruct
```

Commands inside the chat:

| Command | What it does |
|---|---|
| `/help` | What the assistant can do, with examples |
| `/tools` | List the helper functions |
| `/history` | Show the messages kept in memory |
| `/clear` | Forget the conversation |
| `/quit` | Leave (or Ctrl+D) |

If you installed the dependencies with `pip install -r requirements.txt` instead of `pip install -e .`, the `utilbot` command is not available. Run it as a module from the project folder instead: `PYTHONPATH=src python -m utilbot`.

### Web app

```bash
utilbot-app
```

This opens <http://localhost:8501> in your browser. (Without the installed command: `streamlit run src/utilbot/app.py`.)

1. Pick the provider in the sidebar. It shows whether the needed key was found, and lets you change the model, the memory size and the fallback.
2. Type a message, or click one of the example questions.
3. Every helper call appears above the answer: 🔧 when it is called with its arguments, ✅ with its result, ⚠️ when it failed.
4. **Clear conversation** empties the chat and the memory. The **Helper functions** box lists what the assistant can call.

Use another port with `utilbot-app --server.port 8502`. The conversation is kept when you switch provider, so you can compare engines on the same chat.

### Options

| Option | Description |
|---|---|
| `-p, --provider` | `huggingface` (default), `openai`, `local` or `rules`. Also `UTILBOT_PROVIDER` in `.env` |
| `-m, --model` | Override the model (also `HF_MODEL` / `OPENAI_MODEL` / `LOCAL_MODEL` in `.env`) |
| `--memory N` | How many recent exchanges to remember (default 10) |
| `-q, --question TEXT` | Ask one question, print the answer and exit |
| `--demo` | Run a short scripted conversation and exit |
| `--no-fallback` | Fail instead of answering with the rules when the provider has no key or fails |
| `-v, --verbose` | Show debug logging |

## How it works

1. **Memory** (`memory.py`): every message goes into a plain list. Only the last `N` exchanges are kept (10 by default), so old messages drop off and prompts stay small. Each reply also remembers which helpers it called, which is how the rules understand "And in London?" after a weather question.
2. **Engines** (`engines/`): all engines share one method, `respond(memory, run_tool) -> str`.
   - **Hugging Face and OpenAI** use the same code: Hugging Face's router speaks the OpenAI API at `https://router.huggingface.co/v1`. The engine sends the conversation with the JSON schemas of the four helpers. When the model answers with tool calls, each one is run, its result is sent back as a `tool` message, and the model is asked again, up to four rounds, until it writes a normal answer.
   - **Local** gives the same schemas to the Qwen chat template, which lists them in the prompt. The model answers with `<tool_call>{"name": ..., "arguments": ...}</tool_call>`, which is parsed and run the same way.
   - **Rules** (`rules.py`) match the message against regular expressions and keywords, in order: small talk, name, history, unit conversion, weather, time, follow-ups, math and a few fixed questions. A match either calls one helper or gives a fixed reply.
3. **Helpers** (`tools/`): plain Python functions that return a dictionary with the data and a one-line `answer`. Bad input (a division by zero, an unknown unit) comes back as an error message for the user or the model instead of crashing the chat.
4. **Status lines** (`assistant.py`): every helper call goes through one function, which reports `Calling ...` before and `... returned` (or `failed`) after. The terminal prints them as `[tool]` lines; the web app shows them above the answer.
5. **Fallback** (`assistant.py`): if the engine raises an error, the same message is answered by the rules and a `[note]` line says why.

### Why the calculator is safe

Python's `eval` would run any code typed into the chat. Instead, `calculator.py` parses the expression with `ast.parse` and walks the tree, allowing only numbers, `+ - * / // % **`, parentheses, a fixed list of functions (`sqrt`, `log`, `sin`, `factorial`, `min`, `max`, ...) and the constants `pi`, `e` and `tau`. Names, attributes, strings, lists and every other kind of node are rejected. Exponents are limited to 1000, factorials to 170 and intermediate results to 1e300, so an expression like `9 ** 9 ** 9` is refused instead of freezing the app. It also accepts everyday notation: `^` for powers, `x` and `×` for times, `50%` and `1,000`.

## Project structure

```text
.
├── src/utilbot/
│   ├── app.py               # Streamlit chat
│   ├── launcher.py          # utilbot-app command
│   ├── cli.py               # utilbot command: terminal chat loop
│   ├── assistant.py         # memory + engine + status lines + fallback
│   ├── memory.py            # recent messages in a list
│   ├── rules.py             # rule-based understanding
│   ├── engines/             # Hugging Face, OpenAI, local model and rules
│   └── tools/               # calculator, weather, clock and unit converter
├── tests/                   # unit tests, APIs and models mocked
├── docs/screenshot.png
├── .github/workflows/ci.yml
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## Development

```bash
pip install -e ".[dev]"
pytest --cov=utilbot             # tests never call a real API or download a model
ruff check . && ruff format --check .
```

CI runs lint, the tests and `utilbot -p rules --demo` on Python 3.10 to 3.13 for every push to `main` and every pull request. The web app is tested with Streamlit's `AppTest`.

## Hugging Face models and providers

Hugging Face does not run most models itself. Requests go through its router to an inference provider (Groq, Together, Fireworks, Nebius and others), and a model only works if one of the providers you have enabled serves it **with tool calling**.

- Find chat models that have a provider at <https://huggingface.co/models?pipeline_tag=text-generation&inference_provider=all>.
- Choose which providers you allow, and their order, at <https://huggingface.co/settings/inference-providers>.
- Add a suffix to the model name to control routing: `:fastest` (default), `:cheapest`, or a provider name such as `:together`.
- Other models that call tools well: `Qwen/Qwen2.5-72B-Instruct`, `meta-llama/Llama-3.3-70B-Instruct` (gated: accept the license on the model page first).

## Troubleshooting

The chat prints a hint under the error for the common problems.

| Error | Cause | Fix |
|---|---|---|
| `utilbot: command not found` | The virtual environment is not active in this terminal, or the package was not installed | `cd` into the project, run `source .venv/bin/activate`, and if needed `pip install -e .` |
| `python: command not found` (macOS) | macOS only ships `python3` | Use `python3 -m venv .venv`; inside the activated venv `python` works |
| `No matching distribution found for torch` | No torch build for your Python version yet | Create the venv with Python 3.12: `python3.12 -m venv .venv` |
| `[note] No API key for huggingface` | `HF_TOKEN` not set | Add it to `.env`, or use `-p local` or `-p rules` |
| `403 Forbidden ... sufficient permissions` | Token is a "Read" token | Create a fine-grained token with **Make calls to Inference Providers** |
| `401 Unauthorized` | Key is wrong or revoked | Create a new key |
| `model_not_supported` or a tool-calling error | None of your enabled providers serve that model with tool calling | Pick another model with `-m` / `HF_MODEL`, or enable more providers |
| `402 Payment Required` | Free monthly credit used up | Wait for the reset, or use `-p local`, `-p rules` or `-p openai` |
| `Local mode needs extra packages` | transformers/torch not installed | `pip install -e ".[local]"` |
| `Could not download local model ...` | Download timed out or the connection dropped | Run the command again to resume, use `-m Qwen/Qwen2.5-0.5B-Instruct`, or set `HF_TOKEN` |
| The rules say "I didn't understand that" | The question is outside what the rules know | Rephrase it like the examples in `/help`, or use a model provider |
| A new `.env` key is ignored by the web app | The app reads `.env` when it starts | Stop the app with Ctrl+C and run `utilbot-app` again |
