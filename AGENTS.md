# AGENTS.md — caretaker (repo: `caretaker`, formerly `caretaker-llamacpp`)

> **One controller, many engines.** This repo is the single lifecycle/resource
> controller for every onboarded engine — llama.cpp today, with sglang, colibri
> and strata planned as adapters (`ServerProcess`), not as separate repositories.
> Per-engine repositories are explicitly not created: they would duplicate the
> generic core and put a second controller next to this one, which `PLAN.md` R3
> forbids. Engine adapters stay additive. The old local checkout
> `/home/flip/caretaker-llamacpp` and the old `caretaker-llamacpp.service` unit
> are retired; the current Linux deployment is the `caretaker` unit running
> directly from `/home/flip/caretaker` (see [Current deployment topology](#current-deployment-topology)).

> Canonical AI-agent context voor dit repo. **Eerst lezen.**
> This file is the single instruction source: `CLAUDE.md` and `.goosehints` are deliberately absent, because a second name only duplicates this text and lets the copies drift.
> Current state, verified findings, checks and open review conditions: `./docs/HANDOFF.md`. Implementation plan: `./PLAN.md`. Historical status entries below are not proof of the current checkout or deployment.

## Current deployment topology

- The Linux production systemd unit is `caretaker` (`WorkingDirectory=/home/flip/caretaker`);
  it runs directly from the production checkout, not from a separate deploy tree.
- That checkout is a **detached HEAD** at the reviewed `origin/main` commit
  recorded by the deploy marker. The reviewed deploy runner fetches
  `origin main`, aborts on a dirty tree, checks out the target detached, runs the
  full pytest gate, restarts the unit, and rolls back if the authenticated
  `/status` health check fails. Detached-at-main is therefore the documented
  shape, not drift.
- The old `/home/flip/caretaker-llamacpp*` checkouts and the old
  `caretaker-llamacpp.service` unit are retired. `models.local.settings.yaml`
  at the checkout root is operator-owned host runtime input: it is gitignored
  and must be preserved (never committed, deleted or overwritten by tooling);
  stale `.bak-*` files in the root are ignored history, not deployment input.
- Reproducible running-head check: `scripts/check_deployment_head.py` resolves
  the unit, `/proc/<MainPID>/cwd` and the `ExecStart`/cmdline entrypoint, compares
  `HEAD` with fetched `origin/main`, the dirty tree and an optional deploy marker,
  and prints `PASS`/`FAIL`/`SKIP`. Exact command, exit codes and recorded
  evidence: [docs/deployment.md](docs/deployment.md).

## Product mission and current scope

Caretaker's planned mission is an exceptional cross-platform **resource and service
manager/controller**, complementary to Guardian. [PLAN.md](PLAN.md) is the sole
canonical roadmap: current-main evidence, authority boundaries, OS/backend matrix
and planned R1–R7 tracks. Existing llama.cpp, Comfy, TTS and STT adapters are not a
generic controller. Linux systemd and Windows direct/NSSM paths exist; macOS is not
established by portable Python tests or the non-Windows systemd default.

Caretaker executes host lifecycle/resource control; Guardian owns client policy,
service selection, traffic and application protocols. Never introduce a second
lifecycle owner, generic remote command execution or a duplicate gateway. Preserve
compatibility and prove behavior before claiming support, security or performance.

## Context and history pointers

Read [docs/HANDOFF.md](docs/HANDOFF.md) only for current state, named open work or
continuation; findings belong in [docs/AGENT_JOURNAL.md](docs/AGENT_JOURNAL.md).
[docs/archive/agent-instructions-2026-09-22.md](docs/archive/agent-instructions-2026-09-22.md)
is the declared history archive, including verbatim replaced issue-24 context.
Keep stable rules/pointers here; dated status stays cold. Preserve historical
entries below rather than treating them as current deployment evidence.

## Historical Guardian extraction context (F0–F7)

The original split originated in Guardian's F5 specification
(`docs/IMPLEMENTATION_PLAN.md`, historical F0–F7 migration plan). The sequence
below is retained history, not the current product roadmap, present ownership
contract or proof of deployment. Current Caretaker work is canonical in
[PLAN.md](PLAN.md); Guardian's active roadmap is `docs/ROADMAP.md` in its repo.
Historical phase sequence:

- **F0–F4 (GEMMERGED):** foundation/rename, CI, per-provider config (F2),
  local als managed provider (F3), en **F4 = registry/keuze/discovery
  ontdraaien uit `engine/manager.py`** → de gateway-laag
  (`app/local_inference/model_registry.py`, `ModelRegistry`). Die logica
  **blijft definitief in de gateway** — dit repo neemt hem NIET over.
- **F5 (DIT REPO, nu):** caretaker-daemon + local passief. De gateway wordt
  een passieve provider-entry (`base_url: http://127.0.0.1:11440/v1`,
  `management_url: http://127.0.0.1:11441`, `managed: false`) en praat via de
  control-API (`:11441`, `CARETAKER_KEY`-Bearer) met deze manager.
- **F6 (daarna):** Windows/14700K-provider (NSSM; elke manager leest zijn
  EIGEN `models.local.settings.yaml`).
- **F7 (slot):** cut-over naar de nieuwe dir + legacy bevriezen.

**Gateway-wiring-blauwdruk (essentieel voor fase-1/2-contract):**
`~/guardian-llmprovider-gateway/docs/F5_GATEWAY_WIRING_ANALYSIS.md` — kaart
van alle lifecycle-aanroep-sites in de gateway (traffic/background/admin/
discovery), wat verhuist (`load`/`switch_model`/`unload`, health-verificatie)
en wat NIET verhuist (registry/keuze, `is_switch_allowed`, idle-unload-
beslissing, admin/status/metrics-readouts) + risico's die het API-contract
bepalen (`POST /ensure`, `POST /unload`, `GET /status`, allen Bearer).

## Git, review and merge rules

- After the final **push**, and every subsequent push, post a comment whose body
  is exactly `/review` from the human account `m0nk111` here; bot senders are
  ignored. A pre-push request or model-suffixed request alone does not satisfy it.
- Require a **completed independent review of the current head**, all findings
  fixed or evidence-answered and threads handled, and passing checks. Verify
  findings before accepting or refuting them. No self-approval. Failed/cancelled
  infrastructure is not a clean review; preserve issue #21 as unresolved until
  actual current-head review evidence proves otherwise.
- The waiting window is the operator's live setting — read it from
  `~/.dsh/AGENTS.md` and `~/.agents/AGENTS.md` at merge time (15 minutes
  globally since 2026-12-08; a number written here never overrides it). Record
  its anchor: the last outstanding review answer, or for no findings the completed
  current-head review plus green checks, whichever is later; never before the
  latest push. A closing comment is normal, **not a prerequisite**. At merge time
  read all latest comments/reviews/commits, handle new activity (restart the clock
  if it needs a reply/fix/decision), refresh base/head/merge state and reverify
  checks. Silence is not evidence of a completed review. Global rules govern
  merge authority.
- Authentication, secrets, migrations, deployment and dependency majors retain
  explicit human gates regardless of the clock. Never change a deployment,
  restart a service or repair another repository merely to unblock review.
- Do not touch externally owned `ecc-tools[bot]` PRs. Current review/deployment/
  coverage evidence belongs in the handoff; do not close #19/#21/#22 by inference.

## Historical status (original 2026-08-28 heading; later entries retained)

- **Watchdog-wiring (2026-09-25, branch `f-watchdog-wiring`, PR open):**
  de 2026-09-16-handoff ("`start_watchdog()` wordt nergens aangeroepen — de
  watchdog draait op geen enkele host") is geïmplementeerd: `_lifespan` armt
  `start_watchdog()` bij startup met env-knobs
  `CARETAKER_WATCHDOG_{ENABLED,INTERVAL,INITIAL_BACKOFF,MAX_BACKOFF}` (defaults:
  aan, interval 15 s, backoff 5→60 s) en stopt hem in de shutdown-finally.
  **Fail-open:** een kapotte models-config blokkeert de API-boot niet (warning +
  verder zonder watchdog; routes blijven de config-fout per request tonen) — én
  de arming zelf: een raisende `start_watchdog()` valt onder dezelfde dekking
  (PR-#12-review-fix, gepind). Managers zónder watchdog-surface (test-doubles)
  worden met een warning overgeslagen. **Slaap-veiligheid bewezen:** een slapende llama-server
  (`--sleep-idle-seconds`, windows b10964) antwoordt /health 200 + /props 200
  (`is_sleeping: true`) en wordt alléén gewekt door een generatie-request
  (upstream `tools/server/tests/unit/test_sleep.py`) — de health-probe kan een
  slapende, gezonde server dus nooit foutief herstarten en wekt hem niet.
  9 pins in `tests/test_watchdog_wiring.py`; **176 tests groen** (143 s lokaal,
  py3.14-venv), ruff clean op de aangeraakte files.
  **Ruff-debt vastgesteld (out of scope gelaten):** lokaal ruff 0.16.5
  default-select flagt 21 pre-existing bevindingen in comfy/tts/stt + hun tests
  (I001/S110/ASYNC230/SIM115/SIM102/PLW0602/UP041/RET501/RUF059); CI is groen
  met een oudere/laxere ruff — volg-item: ruff-versie pinnen óf opkuisen.
  **Audit 2026-09-25 (operator-vraag "is er al iets gedaan?"):** watchdog-,
  backend-key- en OOM-handoffs zijn nergens geïmplementeerd; géén
  ongeautoriseerd knutselwerk (lokaal = draaiende service == HEAD; teams-host
  clone heeft alléén geautoriseerde host-config-drift + een stale
  `--api-key`-comment; GitHub: alle feature-PR's gemerged, #1–#11).
- **Bootstrap-fase GEDAAN (2026-08-28, PR #1 `f5-bootstrap` — review-loop
  actief).** Skeleton van PLAN.md §1: `pyproject.toml` (package `caretaker`,
  Python >=3.12), `caretaker/` (`__main__.py` uvicorn-runner,
  `config.py` loader, `manager_llamacpp.py`-skeleton, `server.py` met de 3
  control-routes + auth-gate), `deploy/systemd/` (Linux-template; Windows
  NSSM), `tests/test_bootstrap.py` (**12 tests groen**), `requirements.txt`
  + `.github/workflows/python-ci.yml` (org-reusable, python 3.12 — de
  self-hosted pool heeft de deps daar pre-installed; de reusable doet
  `pip install --no-deps -r requirements.txt`).
  - **Auth-gate:** leest `CARETAKER_KEY` uit env; zonder → 503, foute key →
    401, constant-time via `hmac.compare_digest` op UTF-8-bytes (non-ASCII
    key veilig). HTTP-headers zijn ASCII-only — non-ASCII client-token is
    fysiek onmogelijk.
  - **Config-loader:** `load_models_config()` uit `models.local.settings.yaml`
    (pad via `CARETAKER_MODELS_FILE`); foutafhandeling volledig →
    `ModelsConfigError` (missing/OSError/UnicodeDecodeError/YAMLError + type-
    validatie: top-level mapping, `models`/`aliases` mappings).
  - **Bind host/port configureerbaar:** `CARETAKER_HOST`/`CARETAKER_PORT`,
    default loopback `127.0.0.1:11441` (test-pinned; remote-gateway F6 zet
    LAN-interface).
- **Fases A–E (PLAN.md §2–§6):** **Phase A–D GEMERGED — zie hieronder**; E (multi-host/Windows) + de gateway-wiring (§7) staan nog open. De lifecycle-kern
  (~1050 regels) verhuist uit
  `guardian-llmprovider-gateway/app/engine/manager.py`:
  A = lifecycle core (spawn/stop/reload + args-bouw byte-identiek), B = drift,
  C = watchdog + VRAM ✅, D = idle-unload-contract ✅, E = multi-host/Windows.
- **Phase B (drift-contract) GEMERGED (2026-08-29, PR #4 → main, squash-commit `d0bc1d7`):**
  `POST /ensure` is de correcte idempotente repair-primitive (drift her-detecteren →
  reload; niet gedrift → no-op) en `GET /status` rapporteert `needs_reload` voor
  discovery. `Caretaker.check_drift()` (publiek, pure wrapper over `_config_drifted`,
  ValueError op onbekend model); `health()` met `needs_reload`. `/ensure`: 200
  `{ok, loaded_model}`, 404 `model_not_found`, 503 `model_load_failed` + `crash_details`,
  422 `invalid_request` — **top-level error-bodies (geen `detail`-wrapper)** zodat de
  gateway direct op `error` kan branchen. `server.init(manager)` voor test-injectie +
  lazy `_manager()` singleton; `/unload` blijft 501 (Phase C); auth-gate intact.
  **Review-les ronde 1 (2 terecht):** (a) `health()` mag drift NIET tegen de loaded
  runtime-vision-mode vouwen — `_resolve_runtime_vision_flag` resolved `enable_vision=None`
  voor het actieve model naar `current_vision_enabled`, dus zélfs `check_drift(model)`
  maskeert een mmproj-config-wijziging (bewezen: args-hash bleef identiek). Fix =
  interne `config_vision`-parameter op `_compute_launch_signature`/`_config_drifted` die
  de config-*default* forceert (mmproj-aanwezigheid; bypass loaded-mode-shortcut);
  `health()` → `_config_drifted(model, enable_vision=None, config_vision=True)`.
  (b) `bool` is een `int`-subklasse → `context_hint: true` glipte door validatie; nu
  expliciet afgewezen (422). Beide gepind door regressietests. **54 tests totaal, ruff
  clean.**
- **Phase C (watchdog + VRAM-slot + /unload) GEMERGED (2026-08-29, PR #5 → main, squash-commit `747d8fb`):**
  - **`caretaker/vram.py` (nieuw):** `VramScheduler` (guardian-port uit
    `app/local_inference/models.py`) + `get_model_size_mb` (config `size_mb` > naam-heuristics
    > 0). De scheduler houdt `active_sizes` bij **per acquire** (niet herberekend uit de naam —
    een geconfigureerde `size_mb` zou anders als 0 tellen en de budget-check liegen).
    Acquire blokkeert op `asyncio.Condition` tot de som van actieve sizes + nieuwe ≤ limit;
    `release` notificeert. `VramLimitExceededError(ValueError)`: een model dat alleen al
    > budget is faalt nu fast-forward i.p.v. eeuwig te wachten.
  - **watchdog:** `start_watchdog()/stop_watchdog()` (idempotent, **niet auto-startend** —
    de F5-deploy-wiring start hem expliciet), `_watchdog_tick` (testbare kern: health-probe →
    crash-record → restart met backoff; verdubbelt op `ModelLoadError` tot `max_backoff`),
    `_watchdog_loop` (achtergrondtaak). `_switch_in_progress`-race-guard tegen concurrent
    loads. `_watchdog_retry_model`: na een mislukte force-restart (switch_model wist
    current_model) blijft de tick hetzelfde model herstarten met backoff.
  - **`switch_model(force=True)`:** skipt de no-op-fast-path — de watchdog moet een dode
    backend kunnen herstarten óók bij zelfde model + geen drift.
  - **VRAM-slot in switch_model:** `vram_limit_mb` (config-veld `vram_limit_mb` in
    models.yaml root of constructor) + `check_vram`-kill-switch. Een swap A→B released A's
    slot **vóór** acquire(B) (anders deadlock: ruimte die alleen de geblokkeerde switch zelf
    kon vrijgeven); same-model reload/restart behoudt het slot (no double-acquire); de
    except-tak herstelt A's slot bij een mislukte swap vóór de stop (slot-leak) óf released
    model_name ná de stop. `_switch_in_progress` + `build_runtime_config` leven **in** de try,
    zodat een raise daar de flag altijd cleart (stuck-flag → watchdog permanent uit).
  - **`POST /unload`** → `manager.unload()` (idempotent): 200 `{ok, is_unloaded}`, 500
    `unload_failed`; alle routes live sinds C (geen 501-stub meer — bootstrap auth-test
    bewijst de gate nu via dummy-manager-injectie). `/ensure` kent nu ánders:
    503 `vram_limit_exceeded` (geen crash_record) vóór 404 `model_not_found` — let op de
    **except-volgorde** (subclass vóór base).
  - **Review rondes: ronde-1 3 terecht (deadlock, acquire-fail-fast, one-shot-retry) +
    ronde-2 2 terecht (slot-leak, stuck-flag) — alle 5 in 2 fix-commits (`4dee835`,
    `2b8adea`) met regressietests. 76 tests totaal, ruff clean.**
- **Phase D (idle-unload-contract) GEMERGED (2026-08-29, PR #6 → main, squash-commit `b4ef3d1`, review schoon — 0 threads):**
  - `health()`/`GET /status` rapporteert nu `loaded_at` + `idle_since` (unix-epoch van de
    laatste succesvolle load; beide `null` na unload/stop). **De caretaker ziet geen
    requestverkeer** — dit is een load-age-proxy; de gateway combineert `idle_since` met
    zijn eigen `last_request_time` vóór hij `POST /unload` roept (beslissing in gateway).
  - Het **unload→ensure-herstelcontract** is API-level gepind: `POST /unload` → `/status`
    is_unloaded=true → `POST /ensure {model}` → 200 + loaded_model → `/status` loaded —
    exact de 503 → /ensure-recovery-pad die de gateway-wiring straks gebruikt.
  - VRAM-accounting blijft waarheidsgetrouw over herhaalde unload→ensure-cycli (geen
    slot-leak, geen spurious crashes). Test `test_ensure_recovers_after_unload_api` pinnt
    de restart-assert (start-count ≥ 2, ensure is een echte reload, geen no-op).
  - **81 tests totaal, ruff clean.**
- **Ensure-response-contract verrijkt (2026-08-30, PR — gateway `caretaker_runtime`-tranche 2 is gemerged, guardian PR #12 → squash `1402b10`):**
  de gateway's remote-first hotpath consumeert nu drie daemon-geautoriseerde
  velden uit het `/ensure`-ANTWOORD i.p.v. gateway-side heuristiek (probes,
  flag-detectie): `switch_model` retourneert een bool `fresh_load` (True =
  echte (re)load — de backend is vers gestart en in-memory sessie-state is
  weg; False = no-op fast-path — de live sessie is authoritatief, restore
  zou die overschrijven), en het 200-antwoord is nu
  `{ok, loaded_model, fresh_load, vision_enabled, needs_reload}` waar
  `vision_enabled` de daemon's eigen resolutie is van de flag waarmee het
  geladen process draait (authoritatief boven gateway-probes). Zodra de
  gateway tegen deze daemon praat, activeert zijn `supports_fresh_load`-gate
  (re-gevalideerd op elke 200) automatisch de context-restore, en de
  daemon-confirmed `vision_enabled` wint boven de lokale mmproj-probe.
  **Review-les (1 terecht):** de no-op fast-path liep "already active" terug
  zonder de backend-health te checken — een crash tussen watchdog-ticks kan
  `current_model` gezet achterlaten met een DODE llama-server, en /ensure zou
  dan liegen (`ok: true, fresh_load: false` op een dode backend). Fix: de
  no-op-gate eist nu een geslaagde `server_process.health_ok()`; bij een dode
  backend wordt de no-op geweigerd en herlaadt de ensure de backend (healing,
  fresh_load=True). Gepind door `test_switch_model_noop_refused_when_backend_dead`.
  **Gepind:** `test_switch_model_returns_fresh_load_semantics` (no-op False,
  cold load True, reload-na-unload True) + 
  `test_ensure_response_carries_fresh_load_and_vision_contract` (API-level:
  ensure → fresh_load True → herhaald ensure → False → unload→ensure → True).
  **84 tests totaal, ruff clean.**
- **Strict /ensure-modelverificatie (2026-09-01-incident, branch `f6-phase-e-windows-process`):**
  het 2026-09-01-incident (verkeerde launcher draaide na de stop/start het OUDE
  model; de warn-only-verificatie logde de mismatch maar `/ensure` antwoordde
  tóch 200 "model loaded" — ook op de daaropvolgende no-op-ensure) is gefixt in
  de verificatie zelf. `_verify_backend_model` (warn-only, fail-open) is
  vervangen door **strict** `_verify_loaded_model(model)`: GET `/props` met
  korte timeout (`DEFAULT_PROPS_TIMEOUT = 5.0`, nieuwe constante; /health wordt
  eerst bounded gepolld), vergelijkt `model_path` (fallback `model`) met de
  geconfigureerde `path` van het **opgevraagde** model; de HTTP-aanroep zit in
  `_fetch_props` (het enige mockpunt voor tests). Na élke echte (re)load ÉN op
  de no-op-fast-path ("already active") moet /props het juiste model bewijzen;
  bij mismatch na een (re)start volgt **exact één** gebonden retry (nog een
  stop/start-cyclus + wait + verify, `_retry_verified_start`; de args-file
  staat er al, de launcher leest hem bij de start opnieuw) en nog een mismatch
  → nieuwe `ModelMismatchError` (model/expected/actual) → `/ensure` **503**
  `{"error": "model_mismatch", "message", "expected", "actual", "model"}` —
  nooit succes. De no-op-path weigert bij mismatch de no-op en valt door naar
  de echte (heal-)reload (zelfde patroon als de dode-backend-weigering van
  2026-08-30); blijft de backend daarna fout → 503. Bij een definitieve
  mismatch wordt de active-model-bookkeeping gewist (`current_model=None`,
  vision=False → `/status` rapporteert needs_reload=true; VRAM-slot wordt in de
  except-tak released). `/props` onbereikbaar/niet-parseerbaar telt óók als
  verificatiefout (**fail-closed**, `actual: null`) — de oude fail-open was de
  incident-kern. 200-body ongewijzigd backward-compat
  (`{ok, loaded_model, fresh_load, vision_enabled, needs_reload}`); auth
  ongewijzigd; `/unload`//`/status`//`/health` onaangetast; onbekend model
  blijft 404 `model_not_found` (nu gepinnd: géén props-call vóór validatie).
  **Latent-items: ALLE DRIE opgelost** — (2) heal-reload context-save onder de
  doelmodel-naam gefixt in PR #9 (`0c19ed7`, `_skip_next_context_save`-guard);
  (1) alias-resolutie + (3) `_loaded_at`-oddity gefixt in PR #10 (`f0bdeb6`):
  `resolve_model_alias()` (bounded walk) aan de switch_model-ingang maakt elke
  naam uit de host-config adresseerbaar (gateway blijft F4-alias-autoriteit;
  double resolution is harmloos), en de failed-switch-path cleared nu
  `_loaded_at` + de skip-flag (truthful health(), geen phantom save-skip).
  **101 tests groen (10 nieuw: `tests/test_ensure_verification.py`), ruff
  clean** (incl. opkuizen van de pre-existing I001-importsortering in
  manager_llamacpp.py — importblok was identiek op HEAD).
- **Latent-items PR #10 (2026-09-02, gemerged):** alias-resolutie +
  failed-switch bookkeeping — 6 pins in `tests/test_latent_items.py`; suite
  112 passed; live: /ensure met alias `qwen3.8-uncensored` → 200 in 0,08 s
  (no-op, canonieke naam gerapporteerd).
- **Plan-only. Niks gebouwd, repo leeg** = VERLEDEN — zie boven.

### Phase A (lifecycle core) — status

- **`caretaker/paths.py` (nieuw):** centrale deployment-literals met env-override
  (gelijk aan guardian `app/paths.py`-patroon): `CONFIG_DIR`
  (`CARETAKER_CONFIG_DIR`, default `<repo>/config`), `CURRENT_MODEL_{ARGS,ENV,SIG}_FILE`,
  `LLAMA_SLOTS_DIR` (`CARETAKER_LLAMA_SLOTS_DIR` → valt terug op
  `GUARDIAN_LLMPROVIDER_GATEWAY_SLOTS_DIR` → `~/llama_slots`), `LLAMA_SERVER_BIN`
  (`LLAMA_SERVER_BINARY`/`LLAMA_CPP_OFFICIAL_ROOT`, default
  `~/llama_cpp_official/build/bin/llama-server`), `SERVER_URL`
  (`CARETAKER_SERVER_URL`, default `http://127.0.0.1:11440`), `SYSTEMD_SERVICE`
  (`CARETAKER_SYSTEMD_SERVICE`, default `llama-server`). **Call-time helpers**
  `llama_slots_dir()`/`server_url()` lezen env op aanroep-tijd (tests zetten env
  na import — de module-constanten zouden die anders niet honoreren).
- **`caretaker/manager_llamacpp.py`:** `Caretaker`-klasse krijgt `config_path`-injectie
  (default `CARETAKER_MODELS_FILE`) én `server_process`-injectie (default
  `SystemdServerProcess`). Geen module-globale `manager = Caretaker()`-singleton
  (import is veilig zonder models-file; server.py instantieert in Phase C). Overgezet
  gedrag-neutraal: `_resolve_vision_mmproj`/`_resolve_runtime_vision_flag`/
  `_resolve_runtime_value`/`build_runtime_config` (van `model_registry.py`),
  `_build_args_string`→`(str, env_dict)` (**byte-identiek aan guardian**, `<repo>`/
  host/port/slots via paths), `_write_server_args`, `_save_context`/`_load_context`,
  `_free_gpu_memory`/`_get_comfyui_url` (uit `services.comfyui_url` of
  `CARETAKER_COMFYUI_URL`)/`_request_comfyui_free`, `_compute_launch_signature`/
  `_read_persisted_signature`/`_write_persisted_signature`/`_config_drifted`,
  `_wait_for_health` (poll `{server_url}/health`, crash-loop via
  `server_process.restart_count()`/`is_failed()`), `_detect_crash`/`_extract_crash_error_from_lines`,
  `_verify_backend_model` (vereenvoudigd: `/props`-path-check, warn-only), `switch_model`
  (zonder registry/keuze/pinning/switch-allowlist), `unload` (double-unload-guard incl.
  `current_model=None`).
- **`ServerProcess`-interface** (in `manager_llamacpp.py`): ABC met `start`/`stop`/`health_ok(url)`/
  `restart_count`/`is_failed`/`crash_error`/`service_exit_code`. `SystemdServerProcess` =
  `sudo systemctl start|stop <service>` via `create_subprocess_exec`; `DirectServerProcess`
  spawns `LLAMA_SERVER_BIN` met arg-array uit `current_model.args` (nieuwe process-group,
  `os.killpg` bij stop; Phase E/Windows-voorloper). Health/crash-introspectie loopt via de
  interface (Direct geeft 0/False/"Unknown").
- **`caretaker/config.py`:** `load_models_config(config_path=None)` (optionele
  path-injectie, default-behavior ongewijzigd) + `comfyui_url(config_path=None)` —
  de 12 bootstrap-tests blijven groen.
- **`tests/test_phase_a.py` (nieuw, 11 tests):** args-goldens (full/minimal/vision-override),
  apples-to-apples guardian-cross-check (in-process import, skip zonder guardian-repo),
  fake-`ServerProcess` (no-op, stop→start→health-flow, `ModelLoadError` bij health-fail,
  unknown-model guard), `unload`-guard. **Test-tip:** `patch_paths`-fixture monkeypatcht
  `CURRENT_MODEL_*` naar tmp — anders schrijft switch_model naar het echte
  `<repo>/config/`-dir.
- **Weetje (gedrag neutraal):** guardian `build_runtime_config` op een `{path}`-ook-model
  geeft `context=None`/`ngl=None` (injecteert géén default), dus `_build_args_string`
  produceert `-c None -ngl None` — dat IS de guardian-identieke output (de `4096`/`99`-
  default geldt alleen bij afwezige key). Golden-test pinnt dit bewust.

## Current lifecycle and resource ownership rules

- The manager serializes llama switch/unload/stop and generation-validates watchdog
  observations. API lifespan arms/stops the config-gated watchdog; old “not wired”
  or “caller must wire” entries below are history, not present behavior.
- Llama `idle_since` is load time, not last inference activity. Guardian decides
  traffic-idle unload; Caretaker executes it. TTS/STT own ensure-refreshed timers;
  Comfy has adapter-specific queue/connection checks. None establishes a global
  active-work lease or universally safe cross-service eviction contract.
- Existing resource accounting/probes are limited. Unknown GPU usage is not proof
  of free capacity; the planned conservative R5 policy is not a claim about today's
  fail-open NVIDIA probes or estimated-size VRAM scheduler.
- Control routes require the per-daemon `CARETAKER_KEY`: missing/non-ASCII key
  yields 503 per request; missing/wrong client key yields 401. This is not TLS,
  fine-grained authorization or a startup bind prohibition. Backend credentials
  are separate. Non-loopback transport/exposure and least privilege require the
  R6 threat model and explicit authorization; do not expose the Comfy wake proxy
  on the assumption that control-route Bearer auth protects its raw TCP listener.
- [PLAN.md](PLAN.md) owns the target desired/observed/generation, adapter, resource,
  lease/drain, native support, diagnostics/security and benchmark contracts.
  Historical split tables/API/topology are archived, not parallel current canon.

## Historical deployment topology (operator 2026-08-26; not current verification)

**De manager is per GPU-host** (niet alleen lokaal):

```
ai-kvm-2 (Linux, GPU #1)              14700K (Windows, GPU #2)
  gateway + caretaker                    caretaker (eigen proces)
  llama-server :11440                    llama-server.exe (CUDA) :11440
  management_url :11441  ◄── HTTP ──►  management_url :11441 (192.168.1.x)
```

- Gateway alleen op ai-kvm-2, praat met beide managers via `management_url`.
- **Windows:** geen systemd → NSSM/scheduled task; elke manager leest zijn
  EIGEN `models.local.settings.yaml` (GGUFs met Windows-paden, geen kopie
  van de Linux-lijst).
- `providers.settings.yaml` op ai-kvm-2 verwijst naar beide management_urls
  (`http://192.168.1.35:11441` + `http://192.168.1.x:11441`).

## Historical environment evidence (dated below; not live verification)

- **llama-server binary (sinds 2026-10-21):** `~/llama_cpp_official/worktrees/b11790-tq4/build/bin/llama-server`
  — unified TurboQuant+ merge (`1837d005f` = upstream b11790 `0efe8e4c6` + fork
  turbo2/3/4-KV CUDA + DFlash/eagle3-era entries; merge-verliezen hersteld:
  DSV4_HC CPU-dispatch + Q2_0 CPU-traits voor GSQ-RCO quants). Ondersteunt
  zówel `qwen4exp` (Flash-Next + draft-mtp) als `kv_type: turbo4` — de 15
  turbo4-registry-entries zijn weer launchable. Rollback: vanilla b11790 =
  `worktrees/qwen4exp-latest/build-latest`.
- **Huidige lokale llama-server:** systemd-unit `llama-server.service`
  (ExecStart = caretaker-launcher
  `WorkingDirectory=/home/flip/caretaker-llamacpp/scripts`,
  `ExecStart=scripts/start_llama.sh`), poort `127.0.0.1:11440`.
  Binary-pin via drop-in `30-flashnext-backend.conf`
  (`Environment=LLAMA_SERVER_BINARY=...` + `TURBO_AUTO_ASYMMETRIC=0`,
  overgezet uit de verwijderde `20-turboquant-backend.conf`; de oude
  `10-b1295-backend.conf` is eveneens verwijderd — 30- is de enige pin).
  Start-args uit `config/current_model.args` (caretaker schrijft die uit
  `models.local.settings.yaml`): Flash-Next IQ3_S, `-c 150000 -ngl 99
  -ctk/-ctv q8_0 --spec-type draft-mtp ... -ot exps=CPU --load-mode none`.
- **Slots/context-save:** `~/llama_slots/` (`auto_save_*`-bestanden).
- **Guardian (de gateway-kant):** systemd-unit `llama-guardian.service`,
  venv `~/guardian-llmprovider-gateway/venv`, nginx-mux op `:11434`/`:11435`/`:11436`.
- **Caretaker-controlpoort:** `11441` (bind via `CARETAKER_HOST`/`CARETAKER_PORT`).
- **Zoekstack (user-basis):** searxng `127.0.0.1:28082`, kindly-web-search
  MCP `127.0.0.1:28083` — niet de kyberm0nk-containers (28080/28081) gebruiken.
- **Browser-automatisering:** Playwright MCP (headless chromium) beschikbaar.

## Critical rules / conventies

- **Lifecycle concurrency:** public `switch_model`, `unload` and `stop` serialize
  through the manager's lifecycle lock. Private `*_locked` helpers require that
  lock; never call a public locking wrapper while holding it. Watchdog observations
  must be generation-validated under the lock after probes/backoff, before crash
  handling (which stops the backend) or restart. Keep backoff outside the lock so
  foreground operations can supersede recovery. Regression coverage:
  `tests/test_lifecycle_concurrency.py`; current evidence: `docs/HANDOFF.md`.
- **ComfyUI `/free` is asynchronous (caretaker#103):** `POST /free` only sets
  prompt-queue flags; ComfyUI's prompt worker applies them only after the running
  prompt finishes, so HTTP 200 frees nothing while a prompt executes.
  `_free_gpu_memory()` probes `GET /queue`, waits (bounded by
  `CARETAKER_LLAMA_GPU_WAIT_SECONDS`, default 60 s, max 3600 s, `0` = legacy `/free` + 1 s)
  for `queue_running`/`queue_pending` to empty, then posts `/free` again on the
  idle queue and waits for two equal `nvidia-smi` free-memory readings. Budget
  expiry raises `ModelLoadError` (503 `model_load_failed`, no crash record)
  before llama-server starts. Regression coverage:
  `tests/test_llama_comfy_drain.py`.
- **Verification:** run compilation, full pytest and Ruff before claiming a fix.
  Install `.[dev]` in an isolated virtual environment; development-tool versions
  and the minimum supported Ruff Python target are defined in `pyproject.toml`.
  Local commands are in `README.md`; CI uses the same checks on Python 3.12/3.14.
  Ordinary tests must mock production I/O, not depend on live services or turn
  blocked connections into simulated outages. Test-owned loopback listeners need
  explicit scoped permission in the test I/O guard.
- **Comfy wake proxy is request-aware (caretaker#104):** `_prepare_upstream()`
  prefetches the first request head (bounded by `CARETAKER_COMFY_HEAD_TIMEOUT`,
  default 5 s, finite and <= 3600 s else default+warning, and
  `_REQUEST_HEAD_MAX`) and classifies the head before any wake/gate decision.
  Passive GET polls (`/queue`, `/system_stats`, `/object_info`,
  `/history[/{id}]`, `/prompt`, a real websocket handshake on `/ws`
  (`Upgrade: websocket` plus the `Connection: upgrade` token), plus `/api`
  forms; query, trailing slash and absolute-form normalised) never call
  `start_comfy()` and never run `_vram_gate`, `/free`, evict or a connection
  slot: Comfy down answers synthetic 503 `comfy_not_running`, Comfy up forwards
  without a slot. A plain HTTP probe head gets exactly one hop-by-hop
  `Connection: close` (existing `Connection` replaced; only a real websocket
  handshake on `/ws` or `/api/ws` is untouched — arbitrary or incomplete
  `Upgrade` headers still get the rewrite) and the connection is single-request,
  so a later submission on the probe-primed socket is closed/retried on a fresh
  wake/slot/gate connection; non-probe requests replay byte-identically. A
  plain or malformed handshake `GET /ws` is non-probe. Every other request
  keeps the wake/pre-gate/slot/gate path. The prefetched bytes replay first
  through `_pipe(initial=...)` exactly once so `_WorkSniffer` and the idle hold
  still see them. A client sending nothing within the bound is closed quietly,
  while an oversized probe head (> `_REQUEST_HEAD_MAX`) answers 503
  `request_head_too_large` (both never wake ComfyUI). Regression coverage:
  `tests/test_comfy_lifecycle.py`.
- **Readiness budget expiry is a wake timeout, not a load failure (caretaker#226):**
  `_wait_for_health()` returns `HealthWaitResult` (`healthy` / `crashed` /
  `timed_out`, truthy only when healthy). A backend that died on its own, exited
  non-zero, entered failed state, was killed by a signal or crash-looped stays
  `ModelLoadError` → 503
  `model_load_failed` with `crash_details`; a process still alive (or with
  unknown liveness) and no crash evidence when the readiness budget expires
  raises `ModelWakeTimeout(ModelLoadError)` (`CODE_WAKE_TIMEOUT =
  "model_wake_timeout"`) → 503 `{"error": "model_wake_timeout", "message": ...,
  "crash_details": null}`, with no crash record, after stopping the stalled
  backend. Both the primary switch and `_retry_verified_start` use the split;
  do not retune readiness budgets to fix a misreported wake timeout. Regression
  coverage: `tests/test_wake_timeout.py`.
- **Coverage policy:** keep `--cov=caretaker --cov-report=term-missing` with
  `--cov-fail-under=80` in both Python CI matrix jobs. No Codecov upload,
  external coverage status or XML report is required. Measure the `caretaker/`
  package, not the whole checkout; percentages from another scope do not prove
  the gate's margin. Current evidence and superseded upload notes are explained
  in `docs/HANDOFF.md`.
- **Backend credentials:** `CARETAKER_BACKEND_KEY` (env, read per call via
  `backend_headers()`) supplies a Bearer header to the backend-protected calls
  only (`GET /props`, slots save/restore context calls). The health probe stays
  keyless (llama-server exempts /health). Never reuse the control `CARETAKER_KEY`
  as backend credential; unset means keyless backend (current ai-kvm2/teams-host
  deployments). Fixes the 2026-09-11 inter-repo gap (`--api-key` broke /props
  verification). Regression coverage: `tests/test_backend_auth.py`.
- **OOM classification is text-evidence only:** `classify_oom()` inspects the
  crash log text (CUDA phrases take precedence; `"cuda"` in text → cuda source,
  else kernel). Exit codes prove nothing — 137 alone is not OOM, 139 is not OOM.
  `CrashRecord` gained additive fields `oom: bool` + `oom_source: "kernel"|"cuda"`,
  passed through unchanged in the 503 `crash_details` (server.py untouched).
  Regression coverage: `tests/test_oom_classification.py`.
- **Geen hardcoded variabelen.** Paden/poorten/namen/timeouts komen in
  config-YAML (`${VAR}`-expandable) of een paths-module; nooit literals
  "voor het gemak" kopiëren. Een hardcoded waarde die config omzeilt is een
  bug, geen shortcut.
- **Commit-taal:** Nederlands is prima voor operator-facing notities
  (intern project); Engels voor code, API en publieke docs.
- **Commit-identity = de modelnaam van de agent** (zelfde als guardian-repo;
  nooit overschrijven naar `PR-Piet`).
- **Documentation maintenance:** keep durable rules and task-directed pointers in
  this file; current dated state/checks/next actions in `docs/HANDOFF.md`, findings
  in `docs/AGENT_JOURNAL.md`, history in the declared archive. Archive replaced
  dated entries verbatim first; preserve unresolved work and a carry-forward link.
  Do not duplicate a roadmap or append every observation to hot instructions.
- **Subagents maximaliseren (verse context).** De lead houdt het plan,
  kinderen doen mechanisch/implementatie-/meetwerk. Eén schrijver per
  cwd/worktree; serialiseer edits aan gedeelde bestanden.
- **Dit repo is een daemon-repo:** systeemunit (`caretaker`)
  + eigen logging horen erbij zodra er iets draait.
- **Do not duplicate:** Caretaker's canonical roadmap is `PLAN.md`; Guardian owns
  its traffic/policy roadmap. Use the Git/review rules above and global merge
  gates, not superseded historical workflow notes.

## Directory map

```text
PLAN.md             Canonical controller roadmap R1–R7 + historical A–E/wiring specification
AGENTS.md           Dit bestand
pyproject.toml      Package `caretaker` (Python >=3.12; dev: pytest/ruff)
requirements.txt    Runtime dependency list; isolated CI installs the project with .[dev]
models.example.settings.yaml  Documented shape of a host-local models file
                              (placeholder values; live models.*.settings.yaml
                              files are gitignored)
caretaker/
  __main__.py       uvicorn entrypoint (CARETAKER_HOST/PORT, default :11441)
  config.py         load_models_config(config_path?) → ModelsConfig (models/aliases)
                    + comfyui_url() (services.comfyui_url / CARETAKER_COMFYUI_URL)
  paths.py          Deployment-literals (env-override) + call-time llama_slots_dir()/server_url()
  manager_llamacpp.py  `Caretaker` (lifecycle core + watchdog + VRAM-slot) + ServerProcess-interface
                    (SystemdServerProcess / DirectServerProcess), CrashRecord, ModelLoadError
  vram.py           VramScheduler (guardian-port) + get_model_size_mb + VramLimitExceededError
  server.py         FastAPI: GET /status, POST /ensure, POST /unload (+ auth-gate)
deploy/systemd/
  caretaker-llamacpp.service   Historical Linux unit template (still targets the
                               retired caretaker-llamacpp path; live unit is `caretaker`)
tests/
  test_bootstrap.py 12 tests: auth-gate (503/401/non-ASCII-key), config-fouten,
                    routes, entrypoint bind-contract
  test_phase_a.py   11 tests: args-goldens (+ guardian cross-check), fake-ServerProcess
                    switch_model / unload, comfyui_url-resolution
  test_phase_c.py   22 tests: VramScheduler (acquire/release/blokkade/size), switch+VRAM
                    integratie (swap-deadlock, same-model, fail-fast, slot-leak, stuck-flag),
                    watchdog (tick healthy/crash/backoff/retry/loop), /unload + /ensure-503-API
  test_phase_d.py   5 tests: idle-contract (loaded_at/idle_since), /status-API,
                    ensure-recovery na unload (echte restart), unload→ensure-cycli + VRAM
  test_ensure_verification.py  strikte /props-verificatie (incident 2026-09-01)
  test_latent_items.py         alias-resolutie + failed-switch bookkeeping (PR #10)
  test_tts/test_stt/test_comfy_lifecycle.py  engine-lifecycles (TTS/STT/Comfy, 2026-09;
                    details in docs/HANDOFF.md — de kaart hier is niet volledig)
  test_watchdog_wiring.py      9 pins: watchdog-startup-wiring (env-knobs, fail-open beide kanten)
  conftest.py / io_guard.py    Autouse test I/O guard (sockets/DNS/subprocess), scoped listener permissions
  test_io_isolation.py         Guard-behavior pins (violations fail teardown even when swallowed)
  test_lifecycle_concurrency.py 19 race regressions for the lifecycle lock/generation repair
  test_backend_auth.py         4 pins: call-time CARETAKER_BACKEND_KEY on /props + slots, keyless health
  test_oom_classification.py   Text-only OOM pins (137/139 ≠ OOM), additive serialization, 503 passthrough
.github/workflows/
  pr-piet.yml       Review-loop (org-reusable m0nklabs/pr-piet)
  python-ci.yml     Isolated Python 3.12/3.14 checks using project-pinned development tools
                    (pytest-cov measures caretaker/; local 80% floor; no Codecov upload)
```

## Historical handoff entries (current state: docs/HANDOFF.md)

- 2026-08-26: repo aangemaakt (leeg, publiek: `m0nklabs/caretaker-llamacpp`).
  AGENTS.md-scaffold + **`PLAN.md`** (gefaseerd plan fases A–E + gateway-
  wiring) op basis van `GATEWAY_MANAGER_SPLIT.md` + `LAN_GPU_BACKENDS.md`
  (background worker). Operator koos (2026-08-28) **standalone repo** (niet
  monorepo-first) voor F5.
- **2026-08-28: bootstrap gebouwd + review-loop gestart.** Skeleton
  (PLAN.md §1) gebouwd door background worker; lead reviewde + commit +
  PR #1 (`f5-bootstrap`) + `/review`. PR-Piet vond 7 bevindingen, allemaal
  gefixt + beantwoord (of weerlegd): requires-python >=3.12 i.p.v. 3.14;
  OSError/UnicodeDecodeError/non-mapping-validatie in config-loader;
  UTF-8-bytes voor `compare_digest`; **`CARETAKER_HOST`/`CARETAKER_PORT`**
  configureerbaar (loopback default) voor remote-gateway (F6). CI: python-ci
  op **3.12** omdat de self-hosted pool daar de deps pre-installed heeft
  (org-reusable draait `--no-deps`). **12 tests groen**, ruff clean.
  ECC-bot maakte autonoom PR #2 (bundle) — niet aanraken.
  Volgende stap: **Phase A — lifecycle core** (`switch_model`,
  `_build_args_string`, `_write_server_args`, `ServerProcess`-interface uit
  `engine/manager.py` naar `caretaker/manager_llamacpp.py`, byte-identiek qua
  start-args; zie PLAN.md §2).
- **2026-08-29: Phase A (lifecycle core) geïmplementeerd.** Commits `38fb627`
  (Phase A core) + `05c7e9c` (PR-#3 review-fixes) op branch `phase-a-lifecycle`.
  - **`caretaker/paths.py`** (nieuw): deployment-literals met env-override
    (`CARETAKER_CONFIG_DIR`/`CARETAKER_LLAMA_SLOTS_DIR`→`GUARDIAN_*_SLOTS_DIR`/
    `LLAMA_SERVER_BINARY`/`CARETAKER_SERVER_URL`/`CARETAKER_SYSTEMD_SERVICE`) +
    call-time helpers `llama_slots_dir()`/`server_url()`.
  - **`caretaker/manager_llamacpp.py`**: `Caretaker(config_path=None, server_process=None,
    health_polls=…)` + `ServerProcess`-interface (`SystemdServerProcess`/
    `DirectServerProcess`), `CrashRecord`/`ModelLoadError`. Overgezet gedrag-
    neutraal uit guardian: `build_runtime_config`, `_build_args_string` →
    `(str, env)` **(byte-identiek; `--host/--port` uit geïnjecteerde
    `server_url`, `--slot-save-path` uit `llama_slots_dir()`, `--load-mode
    none`; `config["backend"]` wordt genegeerd)**, `_write_server_args`,
    context save/restore, ComfyUI VRAM-free, drift-signature, health/crash,
    `switch_model` (cleart `current_model` op falen — PR#3), `unload`.
  - **`caretaker/config.py`**: `load_models_config(config_path=None)` +
    `comfyui_url(config_path=None)` (bootstrap-tests blijven groen).
  - **`tests/test_phase_a.py`** (19 fase-A tests): golden-args (full/minimal/
    vision/GLM-4.7-Flash-rauw-spiegeling uit guardian `tests/unit/test_manager.py`:
    `test_writes_basic_args`-mirror + `test_write_server_args_ignores_legacy_backend_key`),
    **guardian-cross-check via de guardian-venv in een subprocess**
    (`<guardian-root>/venv/bin/python`; caretaker-venv mist guardian-deps
    psutil/schedule → in-process import is niet betrouwbaar; skip i.p.v. fail
    als guardian-venv/fixture-instantiatie faalt), fake-`ServerProcess`-flows,
    unload-guard, review-fix-testen.
  - **Verificatie:** 31 tests groen (12 bootstrap + 19 fase A), ruff clean,
    py_compile OK. Apples-to-apples: caretaker `_build_args_string` == guardian
    byte-gelijk op dezelfde fixture (ook op guardian SAMPLE-style `ctx`/`ts`-
    legacy-keys; daarom is raw-`build_runtime_config`-path `-c None -ngl None` —
    dat IS guardian-identiek).
  - **Test-isolatie-les (2026-08-29):** de switch/unload-lifecycle-tests die géén
    `patch_paths`-fixture gebruikten schreven/lazen de echte repo-`config/
    current_model.sig` (gitignored). Een achtergebleven `.sig` van een succesvolle
    switch maakte `_config_drifted` ertoe de **no-op-fast-path** te nemen →
    `test_switch_model_failure_clears_active_state` faalde ("DID NOT RAISE").
    **Fix:** élke switch/unload-test injecteert nu `patch_paths` (= per-test tmp
    `CURRENT_MODEL_*`-paden + deterministische env) zodat er nooit in de echte
    `config/` geschreven wordt; suite is daarna robuust ongeacht achterblijvers.
- **2026-08-29 ruff-gate geverifieerd (bleek al groen).** De org-reusable
  `python-ci` draait `ruff check caretaker tests` met de **default-select**
  (`[tool.ruff] target-version=py314 line-length=100`, géén eigen select →
  default = ~F/E). **`ruff check caretaker/ tests/` is schoon** (0 errors) op
  zowel ruff 0.15.15 als 0.16.5; `--select BLE001` = **0 errors** (élke
  guardian-overgenomen broad `except Exception` in `caretaker/manager_llamacpp.py`
  (14×) en `tests/test_phase_a.py` (1×) draagt al `# noqa: BLE001` — bewuste
  guardian-parity keuze, NIET per `--fix` weggespoeld); `--select F` (F401/
  F841/F821/unused) = **0 errors**. Enige risico = een toekomstige ruff die
  BLE001 (of `--select ALL`-regels: S101/COM812/G004/PLR2004/ARG001/…) wél in
  de default neemt — **bewust géén NoDeviate/ignore voor die** zolang de CI
  default-select draait; als de reviewer `--select ALL` wil, zijn er 289 issues
  (52 fixable, géén BLE) — dat is dan een aparte selectiebeslissing.
- **2026-09-01 (incident-fix): strikte /ensure-modelverificatie** op branch
  `f6-phase-e-windows-process` (voltekst → Status-entry "Strict
  /ensure-modelverificatie"): `_verify_loaded_model` strict via /props +
  `DEFAULT_PROPS_TIMEOUT`, één gebonden stop/start-retry bij mismatch
  (`_retry_verified_start`), no-op-path verifieert óók en healt via
  fall-through, definitieve mismatch → `ModelMismatchError` → 503
  `model_mismatch` {expected, actual, model}. Launcher-split-brain zelf was al
  gefixt in `34dec2b`. Tests: `tests/test_ensure_verification.py` (10 nieuw,
  101 totaal). Volgende stap: PR aanmaken + `/review`; optioneel de gateway
  (`caretaker_runtime.py`) het `model_mismatch`-errorveld expliciet laten
  consumeren i.p.v. generieke 503-afhandeling.
- **2026-10-21 (llama.cpp rollover):** binary-pin geconsolideerd — drop-in
  `30-flashnext-backend.conf` wijst naar de unified TurboQuant+-merge
  `worktrees/b11790-tq4/build/bin/llama-server` (merge `1837d005f` = upstream
  b11790 + fork turbo4-KV; twee merge-verliezen hersteld: DSV4_HC_PRE/POST
  CPU-dispatch-cases in `ggml-cpu.c` én de `GGML_TYPE_Q2_0`-entry in
  `type_traits_cpu` — de fork had die verwijderd, maar GSQ-RCO-modellen
  bevatten 9 Q2_0 `ffn_down_exps`-tensors → NULL `vec_dot` → segv onder
  `-ot exps=CPU`; vanilla b11790 als discriminator bewees merge-specifiek).
  `10-`/`20-`-drop-ins verwijderd, `TURBO_AUTO_ASYMMETRIC=0` overgezet naar
  30-. Rollover via caretaker `/ensure` (strict /props OK), canary: health ok,
  MTP-acceptatie 0.55, turbo4-boot OK op de productie-binary. Feiten →
  Omgeving-sectie hierboven; guardian-zijde (registry-spec-executie) →
  handoff guardian-repo.
- **2026-11-10 (historical Codecov implementation, superseded):** the entry
  below records the earlier upload design, not the current workflow. The local
  gate policy and measured CI baseline supersede it; see `docs/HANDOFF.md` under
  "2026-11-13 — Local coverage policy correction". No upload or XML status is
  currently promised.
- **2026-11-10 (Codecov-coverage bedraad):** branch `f-codecov-coverage`,
  issue #22. Root `codecov.yml` maakt `codecov/project` + `codecov/patch`
  **informational** (gemeten les uit m0nklabs/oelala: de default patch-status
  is rood op een docs-only PR zonder dekkbare regels — #236 docs-only rood vs
  #239 code groen; een check die om een correcte reden rood staat leert mensen
  rode checks negeren) en `ignore`t `docs/**`, `tests/**`, `scripts/**`.
  `pytest-cov==7.1.0` in de `dev`-extra (exacte pin, zelfde stijl als
  `pytest==9.1.1`/`ruff==0.16.5`); de Test-stap in `python-ci.yml` houdt zijn
  bestaande args (`tests/ -q -p no:cacheprovider`) en krijgt er alléén
  `--cov=caretaker --cov-report=xml` bij; upload-stap
  `codecov/codecov-action@fb8b3582c8e4def4969c97caa2f19720cb33a72f` — die SHA
  **is** de commit waar tag `v6` (en `v6.0.2`; upstream wijst `v7.0.0` naar
  dezelfde tree) naar wijst, dus de pin is immutabel en het comment `# v6`
  klopt — met `files: ./coverage.xml`, `fail_ci_if_error: false`,
  `verbose: true`. Tokenloos: publiek repo, Codecov-GitHub-App is org-wide,
  nergens een `CODECOV_TOKEN`.
  **Geen extra `ignore`-entries:** `--cov=caretaker` meet alleen de vlakke
  `caretaker/`-package, dus docs/tests/scripts (en de gitignorde
  `caretaker.egg-info/`) staan niet in het rapport; meer paden negeren zou
  speculatie zijn. `.gitignore` kreeg `.coverage` + `coverage.xml` (lokaal
  gegenereerde artefacten).
  **Lokaal (3.12 clean venv, exacte CI-commando):** **335 passed, 1 skipped**,
  ruff clean, `pip check` clean, `coverage.xml` geschreven met 11 files /
  1655 van 2029 lijnen (81,6% line-rate). **CI-bewijs** (upload-log +
  codecov-commitstatus) volgt op de PR; tot dan is dit blok lokaal bewijs.

## Lessons

- **Deployment-head checks must inspect the running process (caretaker#19):** the
  production `caretaker` unit runs from `/home/flip/caretaker`, a detached HEAD
  at the reviewed `origin/main` commit recorded by the deploy marker. A clean
  tree the daemon is not running from is not proof: follow Guardian's
  `read_head_state`/explicit-refspec bounded fetch/PASS-FAIL-SKIP method, but
  compare unit `WorkingDirectory`, `/proc/<MainPID>/cwd`, the git checkout root
  and the unit `ExecStart` + `/proc/<MainPID>/cmdline` entrypoint paths against
  that root (shell-wrapped or unparseable entrypoints are `SKIP`; lexical path
  normalization keeps a venv `python` symlink inside the checkout). Treat
  detached-at-main as the documented shape. Unproven facts (no unit, unreadable
  cwd, fetch failure, no `origin/main`) are `SKIP`, never a false `PASS`; without
  a present marker a live PASS cannot prove which commit the process started
  from. The `--repo` static tree check is labelled as not inspecting the running
  process. `scripts/check_deployment_head.py` is the reproducible check; see
  `docs/deployment.md`.

- **App monitor probes are read-only and totals are live (caretaker#108 slice 2):**
  `GET /apps/status` (`caretaker/apps.py`) may only run `systemctl is-active`/`show`,
  read-only `nvidia-smi` queries and HTTP **GET** readiness probes — never POST/MCP
  initialize, `systemctl start/stop`/sudo or eviction. A readiness GET must carry
  `X-Caretaker-Probe` with the per-process random readiness token (the observer
  excludes exactly that token; MCP SSE also uses GET), must never renew the
  activity lease, and is wall-clock bounded by
  `asyncio.timeout`; its client sets `trust_env=False` so env proxies cannot fake
  readiness; admission reads live `nvidia-smi` totals (the
  per-GPU residual needs the `gpu_uuid` column; fixed Frigate/ffmpeg and transient
  non-app residents are reported, never evicted), not the matrix table's constants.
  A compute-app row is owned by the first matching registry entry (no double count),
  and an entry without `process_match` reports `vram_mb: null` (unknown, not 0).
  `CARETAKER_APPS_FILE` is read at call time; unset/blank is unconfigured and the
  example `config/apps.example.json` is never auto-loaded.
- **App activity lease, observer and `gpu_busy_app_active` (caretaker#108 slice 3a):**
  activity leases live in memory per caretaker process (`caretaker/apps_lease.py`); a
  restart clears them. TTL is the entry's `idle_seconds` captured on the lease at
  renew/touch time (unset -> 600 s; `0` is a zero-length lease that is never
  active); active is strictly
  `now < last_activity + TTL`; sources are `observer` and `touch`. `GET /apps/status`
  and every readiness probe only READ leases and never renew one. The optional
  per-app `observer` registry block is disabled unless present (`enabled` defaults
  true when present), validates host, port 1..65535 and an absolute http(s)
  `upstream_url` (no userinfo/fragment), and rejects duplicate enabled `(host, port)`
  pairs as typed `duplicate_observer_listener` (first entry wins; later entry
  omitted). `observer.listen_host` is loopback-only by default (loopback IPs and
  `localhost`); any other address is typed `observer_non_loopback_not_allowed`
  unless the block sets `allow_non_loopback: true` (boolean, default false) —
  the observer has no auth of its own and renews before upstream auth, so a
  non-loopback bind needs that explicit opt-in.
  `caretaker/apps_observer.py` is an HTTP-only streaming reverse proxy
  started from `server._lifespan`: it renews BEFORE forwarding except requests
  carrying `X-Caretaker-Probe` with caretaker's per-process random readiness
  token (exact match; the old public `readiness` literal is forgeable and must
  not be used), preserves `Authorization`, drops
  hop-by-hop headers, sets Host to the upstream, never parses/logs bodies, returns
  flat 502 for upstream transport errors and typed 426 for WebSocket/Upgrade.
  The observer callback touches the lease store directly with the TTL captured
  from the startup registry — no per-request registry read/validation, so a
  partial write or temporarily invalid entry cannot silence renewal; the
  explicit `touch` route still validates. The request-body pump queues without
  blocking (a bounded body queue hid `http.disconnect` behind a stalled
  upstream) and caps queued bytes (exceeding it returns typed 413
  `app_observer_request_body_too_large`). While streaming, the next-chunk wait
  races `body.disconnected`, so a client disconnect with an idle upstream closes
  the raw response stream; observer shutdown is concurrent with a 1 s uvicorn
  graceful-shutdown timeout so open SSE streams cannot stall teardown.
  Bind/start failures are non-fatal typed errors in `/apps/status` (API stays 200);
  observer registry edits need a restart. `POST /apps/<id>/touch` is the explicit
  renewal (`404 app_not_found` / `400 apps_registry_not_configured`, flat).
  All four ensure routes (`/ensure`, `/strata/ensure`, `/basalt/ensure`,
  `/comfy/ensure`) call the shared guard BEFORE any lifecycle action or lock:
  an active app lease returns flat 409 `gpu_busy_app_active` with `blocking_apps`
  (app + lease), `caller_action`, `retry_after_seconds` and `Retry-After`; default
  is immediate refusal. The guard evaluates leases from the store with the TTL
  captured at renewal, so an unreadable/malformed registry or an invalid/omitted
  app entry cannot disable it; only unset/blank `CARETAKER_APPS_FILE`
  short-circuits. The Comfy wake proxy guards before its pre-start VRAM gate and
  `start_comfy()` itself takes the same zero-wait guard (the `/comfy/ensure`
  route catches the zero-wait recheck and keeps its flat 409, no double wait).
  TTS/STT wake paths are not wired on aikvm3 (caretaker#32), out of scope until
  wired. The opt-in `wait_for_app_lease_seconds` query parameter is
  capped by `CARETAKER_APPS_ACTIVE_WAIT_SECONDS` (read at call time, blank/invalid
  -> 0) and the remaining TTL (maximum across active apps); the guard sleeps
  without holding any lock and re-checks; invalid wait values are a flat 400
  `invalid_wait_for_app_lease_seconds`. Slice 3a does NOT evict, gracefully unload,
  add `/apps/<id>/ensure|release`, SIGKILL, sudo or touch systemctl; harness MCP URLs
  are not moved. Regression coverage: `tests/test_app_lease_observer.py`.

- **Strata component vs program (#95):** `strata-q4-lite` is the Qwen4 *shape
  component*, not the removed second program. Its active package holds the main
  `strata` binary (and `strata-vision`), and `component:strata-q4-lite/strata`
  resolves through Strata's own component resolver to the active installed engine
  package, so the Qwen4 entries keep `exe: component:strata-q4-lite/strata` and
  `arch: qwen4exp_q4_lite`. Never pin a version path (signed-feed updates switch
  the package) or emit the retired `STRATA_QWEN4_ON_MAIN`;
  `caretaker/strata_profile.py` copies both fields verbatim. Background:
  caretaker#95, Guardian #233.

- **Strata manager doubles mirror `admit_unload` (caretaker#93):** `_unload_llama`
  reserves llama lifecycle admission before the diagnostics-only VRAM probe, so a
  busy lock answers `lifecycle_busy` without waiting for the probe timeout. Every
  `Caretaker` double driving the strata surface (`test_strata_surface.py::_FakeManager`,
  `test_strata_model_targets.py`, `test_engine_exclusivity.py::_StrataManagerStub`,
  `test_lifecycle_busy.py`) must implement the same `admit_unload`/`unload` pair, and
  the admission-before-probe order is pinned with a held lifecycle lock plus a slow
  `_measure_free_vram` probe.

- **Death evidence is additive and never blocks the probe (caretaker#73):** an
  unexpected serving-engine death records `event: "engine_exit"`, `at`, raw
  `returncode`, derived `signal`/`exit_code` (negative -> signal, non-negative ->
  exit code, the other `None`), bounded `detail`, and `vram_at_exit`; the same record
  is appended once per generation to the bounded `exit_history` (10, oldest first,
  newest is `last_exit`) and exposed additively on `/strata/status`. Deliberate stops
  and pre-ready failures never append. The free-VRAM probe is a bounded async task
  scheduled from `_record_unexpected_exit()` — never awaited inside that synchronous
  probe/finalizer path — and updates the record in place when it lands; failure,
  timeout or cancellation stores the unmeasured shape with a `reason` and null
  numbers; `stop()` gives pending probes a bounded `EXIT_VRAM_STOP_GRACE` (1 s) to
  land, then cancels/awaits survivors, keeping `_stopping` true until that cleanup
  completes so a failed/cancelled stop is never recorded as a death. `manager_strata`
  imports `caretaker.strata` lazily inside that task because `strata` imports
  `manager_strata` at top level. Regression coverage: `tests/test_strata_adapter.py`.

- **Journal the landed exit-VRAM measurement, not pending/failed/cancelled probes
  (caretaker#118):** `_schedule_exit_vram_measurement` carries the dead pid into the
  probe; only a measurement landed with `reason: null` emits one bounded WARNING
  `strata: engine_exit pid=... at=... signal=/exit_code=... detail=... vram_at_exit={...}`
  (measurement JSON with its own timestamp, cards/total/reason). Pending, cancelled,
  raised and unmeasured results never emit that success-style line and keep the
  existing `_unmeasured_vram` reason path. The `last_exit`/`exit_history` record shape
  is unchanged (pid is log context, not a record field); no new endpoint or persisted
  history; logging is wrapped so it cannot fail the probe. Regression coverage:
  `tests/test_strata_adapter.py` (landed, unmeasured/raises, cancellation, gated stop,
  pending).

- **Label failed exit-VRAM probes with the exit context (caretaker#123):**
  `_measure_free_vram()` resolves the report label from the `_vram_probe_context`
  ContextVar (default `"before the unload"`) and passes it to every
  `_unmeasured_vram(...)` failure; `_measure_exit_vram()` sets `"at exit"` around
  its zero-argument probe call and resets it in `finally`. The unmeasured dict
  shape and the #118 landed-measurement completion log stay unchanged. Keep the
  probe call zero-argument: suite doubles replace `strata._measure_free_vram`
  with no-arg async functions, so a new keyword argument would break them. Pin
  both labels against the real probe with only the `nvidia-smi` child mocked;
  a fake probe returning an unmeasured dict would make the log assertion vacuous.

- **Bound the whole Comfy wake, not just its poll (caretaker#58):** one
  `asyncio.timeout(_wake_timeout_seconds())` in `start_comfy()` wraps the
  `_start_lock` wait, the start command and the readiness poll; check
  `cm.expired()` so only that deadline raises `ComfyWakeTimeout` (budget in the
  message). `_shell()` kills and reaps its direct child on cancellation.
  `_prepare_upstream()` and `POST /comfy/ensure` answer the typed 503
  `{"error": "comfy_wake_timeout", "message": ...}` instead of a silent close
  or `comfy_start_failed`; ordinary wake failure still returns False. The
  budget is a positive finite float (default 90 s; invalid/NaN/inf/<=0
  warn+default). Regression coverage: `tests/test_comfy_lifecycle.py`,
  `tests/test_app_lease_observer.py`.

- **The whole active wake shares one absolute deadline (caretaker#58):** the
  proxy sets `wake_deadline = time.monotonic() + _wake_timeout_seconds()`
  BEFORE its pre-wake probe and carries it through the guard, pre-start
  eviction and `start_comfy()` via the `_wake_deadline` ContextVar (keeps
  existing zero-arg `start_comfy()`/`_shell()` doubles working; a no-arg
  `start_comfy()` still derives its own deadline). `start_comfy()` reserves
  `_shell_reap_reserve()` inside the deadline and `_discard_shell_child()`
  reads `_shell_reap_deadline` so a cancelled child's kill/reap cannot outlive
  the budget. Cap the pre-probe with `asyncio.wait_for` and cap
  `_synthetic_response()`'s inbound drain by the same deadline, or the typed
  503 lands ~0.25 s late. Keep a bounded ≤50 ms `_WAKE_503_DRAIN_GRACE_S`
  after expiry/now so unread request-body bytes cannot RST the typed 503 away
  (a zero-length drain on an expired deadline loses the refusal; a streaming
  body must not hold the drain past deadline+grace — pin it with an
  always-fed reader); the full 2 s drain stays when there is no deadline or
  the deadline is >=2 s ahead. The head read and post-start slot/VRAM gate
  keep their own bounds. Pin the total from pre-probe to 503 with sub-second
  budgets; mutation checks: removing the reserve, reap bound, propagation,
  drain cap or expired-deadline grace must fail. The pre-start evict gate's
  outer `wait_for` cancellation cancels only
  the gate coroutine: the detached `_evict_task` keeps running, books on
  completion and the gate lock frees immediately (pin outer cancellation
  explicitly); a cancelled VRAM probe kills and reaps its child. Scale
  wall-clock wake tests to >=0.2 s margins rather than sub-100 ms headroom.

- **Wait for the observable stop, not a fixed sleep (caretaker#120):** a
  Strata wake-timeout test slept 50 ms from task creation while the wake
  budget only starts inside `_wait_until_ready` after profile generation, the
  two eviction admissions and the launch identity (measured 39–52 ms of setup
  on a loaded host; the stop landed at ~110–137 ms). Wait on
  `_FakeEngine.stop_started` (set as `stop()` is entered, before `stop_gate`)
  with a bounded `asyncio.wait_for` deadline, and put `gate.set()`, a
  conditional `task.cancel()` and the suppressed `await task` in a `finally`
  so a failed assertion cannot leave the shielded `_stop_unready_start` drain
  blocked and hang the single-test run. Keep the intended order: stop called
  by the timeout drain, cancellation delivered while it runs, `drains == 1`,
  `_last_use_monotonic is None` (tests/test_strata_surface.py).

- **No-op releases are not evictions (caretaker#119):** a Comfy evict hook
  reports an explicit outcome: only `True` or a mapping with `released: True`
  means a loaded engine was actually released. `Caretaker.unload()` returns
  `False` for an already-unloaded backend (and the systemd `Unit ... not
  loaded` race), `StrataServerProcess.stop()` returns `False` with no tracked
  handle, and `strata.release_strata()` carries `released` in its reply;
  `_evict_and_record` counts and tenures only the explicit release. A completed
  no-op still counts as a successful gate pass (candidate ordering/retry
  unchanged) but never increments `evict_count`, rolls
  `_last_evict_monotonic` or spends that engine's anti-flap tenure. Fake hooks
  in tests must return `True` (or `released: True`) when they model a real
  release; pins live in `tests/test_comfy_evict_noop.py` and
  `tests/test_comfy_evict_wiring.py` (llama/Strata no-op, loaded releases,
  llama-no-op → Strata ordering).

## References

- **Dit repo: gefaseerd plan** → `./PLAN.md` (canoniek voor caretaker-werk)
- **Gateway-wiring-analyse (F5-contract)** →
  `~/guardian-llmprovider-gateway/docs/F5_GATEWAY_WIRING_ANALYSIS.md`
- Split-plan (bron): `~/guardian-llmprovider-gateway/docs/GATEWAY_MANAGER_SPLIT.md`
- Provider-unificatie: `~/guardian-llmprovider-gateway/docs/LAN_GPU_BACKENDS.md`
- Per-provider config: `~/guardian-llmprovider-gateway/docs/CONFIG_PROVIDER_FILES.md`
- Masterplan (issue #1 in het guardian-repo):
  `~/guardian-llmprovider-gateway/docs/IMPLEMENTATION_PLAN.md`
- Guardian (gateway repository, not a deployment claim):
  `~/guardian-llmprovider-gateway/AGENTS.md`
