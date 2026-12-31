# HANDOFF: ROS2 Launch Doctor

## Current State
- **Milestone 1:** Complete (`d12c6d3`, tag `m1-pass`). `fixtures/topic_mismatch` fixed and verified inside ROS2 Humble Docker.
- **Milestone 2 (in progress):**
  - All 4 fault fixtures built and previously passed once each on `gemini-helium`:
    - `fixtures/topic_mismatch` (wrong remap `/chatter_out` in `demo.launch.py`)
    - `fixtures/qos_mismatch` (`BEST_EFFORT` talker vs default `RELIABLE` listener on `/chatter`)
    - `fixtures/missing_dependency` (`demo_pkg.formatting` omitted from `setup.py`, real `ModuleNotFoundError` crash on launch)
    - `fixtures/bad_tf_frame` (`--child-frame-id base_lnk` typo vs expected `map->base_link`)
  - `--mode baseline` (1 LLM attempt, intended behaviour + build/launch logs + `src/` only, no graph/TF probes, scored by same verifier) completed; line 170 log bug fixed (`effective_retries`).
  - `scripts/run_eval.py` added (runs all 4 scenarios × modes × repeats, saves each run immediately and updates `summary.json` incrementally, continues on `ERROR`/timeout, separates `ERROR`s from repair pass/fail).
  - **Model switched to `gemini-3.5-flash-lite`** for both `doctor` and `baseline`, with a **hard 90s wall-clock subprocess timeout** (`multiprocessing` `spawn` worker terminated/killed on expiry in `doctor/llm.py`).
  - **Unit tests:** `28 passed in 3.41s` (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests`), including a real spawned fake-hanging-process kill test.
  - **Smoke test (`gemini-3.5-flash-lite`, `90s` hard limit — kept separate in `runs/flash_lite_smoke/`):**
    - `fixtures/topic_mismatch` / `doctor`: `FIXED` on attempt **1/3**, **10/10 checks passed**, `llm=3.59s` (`api_attempts=1`, `thought_tokens=0`, `out_tokens=174`), `docker=14.94s` (`runs/flash_lite_smoke/20261231T083201277244Z/result.json`).
  - **Milestone 3 (dashboard polished under `dashboard/`, read-only against `runs/`):**
    - `dashboard/data.py` and `dashboard/app.py` default to `runs/eval_flash_lite_r3` (24 completed `gemini-3.5-flash-lite` runs, including failed `UNRESOLVED` runs).
    - Polished: subtitle under title, amber Step 2 (`"Fault confirmed: N checks failed"`), blue Run button, `"Run details"` expander for path/timeout, `"Gemini API"` label, `REPLAY_ONLY=1` disables Run without Docker/API key, only latest attempt expanded, logs collapsed, Results shows Summary first with all 24 runs in a collapsed expander.
    - `streamlit>=1.40.0` added to `requirements.txt` for hosting.
    - No edits made to `doctor/`, `fixtures/`, or `scripts/`. No Docker or LLM runs started.
  - **Archived old model partial eval (do NOT mix with `gemini-3.5-flash-lite` results):**
    - `runs/eval_20261230T133853Z/summary.json` (`gemini-helium`, `llm_timeout_s=120.0`, 5 of 8 completed before run 6 hung and was cancelled; orphaned container removed): `topic_mismatch` doctor `FIXED` (`40.15s`), `topic_mismatch` baseline `FIXED` (`90.12s`), `qos_mismatch` doctor `ERROR` timeout (`246.69s`), `qos_mismatch` baseline `ERROR` timeout (`136.25s`), `missing_dependency` doctor `FIXED` (`94.00s`).

## How to Run
- **Prerequisites:**
  - Docker Engine running on host; image built: `docker build -t ros2-launch-doctor:humble .`
  - Python venv `.venv/` (`requirements.txt`).
  - `.env` in repo root containing `GEMINI_API_KEY=<your_key>` (gitignored; never commit).
- **Unit tests:**
  ```bash
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests
  ```
- **Single doctor / baseline run:**
  ```bash
  .venv/bin/python -m doctor.loop --scenario fixtures/topic_mismatch --mode doctor --model gemini-3.5-flash-lite --llm-timeout 90
  .venv/bin/python -m doctor.loop --scenario fixtures/topic_mismatch --mode baseline --model gemini-3.5-flash-lite --llm-timeout 90
  ```
- **Streamlit dashboard (dark theme):**
  ```bash
  .venv/bin/streamlit run dashboard/app.py --theme.base dark
  ```
- **Fresh 8-run evaluation (`gemini-3.5-flash-lite`, separate `runs/eval_flash_lite_r1/` dir):**
  ```bash
  .venv/bin/python scripts/run_eval.py --repeats 1 --modes doctor baseline --model gemini-3.5-flash-lite --llm-timeout 90 --runs-dir runs/eval_flash_lite_r1
  ```

## Key Decisions
- **LLM & SDK:** `gemini-3.5-flash-lite` via `google-genai>=2.0.0,<2.34.0` (Python 3.10 compatible; `>=2.34.0` requires Python 3.11+).
- **Hard timeout:** `90s` wall-clock limit per LLM call via a spawned subprocess (`run_worker_with_hard_timeout`) that is terminated/killed if it exceeds `timeout_s`, preventing hung SDK calls from stalling sweeps. Recorded as `status: "ERROR"` with `timed_out=True` (no retry on timeout or rate limit).
- **Model separation:** Never mix old `gemini-helium` artifacts with new `gemini-3.5-flash-lite` evaluation results.
- **Anti-leak & isolation:** Only `<scenario>/src` is copied into a temp workspace and mounted `:ro` into Docker; `expect.yaml`, tests, scenario name, and git history are never sent to the LLM.
- **Anti-cheat checks:** `required_source_substrings` prevents deleting/commenting out failing imports, calls, or TF listeners.

## Known Issues
- `gemini-helium` (previous default) had severe server-side stalls (`53s`–`215s` and one indefinite hang). Replaced by `gemini-3.5-flash-lite` + hard OS-level subprocess kill.
- Legacy Docker builder warning (`buildx` not installed); image builds succeed normally.

## Next Step
- Run the fresh 8-run sweep with `gemini-3.5-flash-lite` (`--runs-dir runs/eval_flash_lite_r1`) and review results before deciding on `--repeats 3` and moving to M3 (web dashboard). Deadline: **Dec 31, 8:45pm IST**.
