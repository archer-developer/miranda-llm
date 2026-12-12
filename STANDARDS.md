# Miranda family standards

**Canonical source: the workspace repo (`miranda-workspace`).** Copies in
service repos are synced by `make sync` — never edit a copy; edit here, sync,
then commit in each affected repo. `make audit` flags divergent copies.

These rules are binding for every Miranda service. The in-depth rationale
and the bootstrap checklist for new services live in
`miranda-service-skeleton/CLAUDE.md` and `README.md`; this file is the
normative summary plus the version policy. A deviation is allowed only with
a documented, specific reason (see Exceptions below).

## Design rules

- **Comments**: write explanatory comments — doc-comments on exported
  symbols, comments on non-obvious logic and on *why* a decision was made.
  This family intentionally diverges from a terse/no-comments default:
  small home-infra services maintained intermittently need carried-forward
  reasoning.
- **No Docker, no CGO.** One static binary (`CGO_ENABLED=0`), host-native
  under `systemd --user`. Database: `modernc.org/sqlite` (pure Go) only.
  Exception: the sandbox's untrusted-code runtime containers.
- **No CI.** `make check` (fmt + lint + test) run locally before every
  commit is the quality gate. Don't add CI config or Dockerfiles without
  discussing it first.
- **Config**: every field has a Go-level default in `internal/config.Default()`;
  `config/config.yaml.dist` is the tracked source of truth documenting every
  field; real `config/*.yaml` are gitignored and partial-merged over defaults
  in order; `validate()` rejects unsafe hand-edited values.
- **Secrets never in YAML**: config stores env-var *names* (`*_env`); values
  come from the process environment; missing required value → fatal at
  startup. `.env` is dev-only convenience and never overwrites real env.
- **Error wrapping**: `fmt.Errorf("<package/function>: <what>: %w", err)`.
- **No frameworks**: plain `net/http` + `ServeMux` method-and-path patterns;
  manual top-down constructor wiring in one `run()`; no DI container, no
  router/middleware library, no mocking framework.
- **Naming**: module path `github.com/archer-developer/<service-name>`;
  binary and `cmd/` directory named after the service (`cmd/miranda-diary`,
  never `cmd/server`).
- **MCP services**: official `github.com/modelcontextprotocol/go-sdk/mcp`;
  typed `XxxInput`/`XxxOutput` with `json` + `jsonschema` tags; return both
  TextContent summary and structured output; validate required fields up
  front.
- **Security**: bearer auth on every non-health endpoint with
  `crypto/subtle.ConstantTimeCompare`; empty token fails closed (500);
  `/healthz` is the only unauthenticated endpoint and leaks nothing beyond
  liveness; never log secret values.
- **Multi-tenant**: every record carries `user_id`; every tool accepts
  `user_id` explicitly; every query filters by it; wrong-owner delete/update
  fails indistinguishably from not-found; `Test*_UserIsolation` is mandatory.
  Sharing is read-only via the owner's `shared_with` allowlist, default-deny.
- **Encryption at rest** (sensitive services only): per-user AES-256-GCM key
  from Miranda's keyring, injected by the orchestrator into whitelisted tool
  args; hex-64 wire format; sentinel verify-before-use; TLS mandatory when
  any user enables encryption; never log the raw key; `shared_with` +
  `encryption: true` is rejected at config load. Reuse the existing pattern
  (`miranda/docs/adr/002-encryption.md`, `miranda-diary/internal/diary/crypto.go`).
- **Testing**: testify only (`assert`/`require`); one short test per
  scenario; `t.Helper()` + `t.Cleanup()` in fixture helpers; narrow
  hand-written interfaces over mocks; in-memory SQLite for store tests.
- **Dependencies**: permissive licenses only, cgo-free. New shared dependency
  or major bump → update `versions.txt` here first, then `make bump`.
- **Deploy**: `MIRANDA_DEPLOY_HOST=user@host ./scripts/deploy.sh` — cross-compile
  linux/amd64, ship binary + systemd `--user` unit, `/healthz` smoke test.
  Deploy never touches host-side `config/*.yaml` or `.env`.
- **UI design**: every Miranda UI (miranda web, baby-terminal PWA, future
  services) builds on the workspace `design-system/` — semantic tokens,
  components, copy rules, both themes. Change tokens/components in the
  workspace repo first; never fork them inside a service.

## Version policy

Machine-readable source: `versions.txt` in the workspace repo. `make audit`
compares every repo's go.mod against it; `make bump DEP=<module> VER=<version>`
applies a change fleet-wide (with `GOWORK=off`), then `make check-all`.

- **Go**: one `go` directive and one `toolchain` directive for the whole
  family (currently `go 1.26.0` / `toolchain go1.27.5`). Change them only via
  `make bump-go GO=<directive> TOOLCHAIN=<toolchain>`, which updates every
  go.mod, the root `go.work`, and `versions.txt` in one pass.
- **miranda-llm**: tag releases (`git tag vX.Y.Z`); consumers pin the latest
  tag — pseudo-versions are a temporary dev state, not a committed pin.
  Local multi-repo dev uses the root `go.work`; service repos never commit
  `go.work` or `replace` directives.
- **Shared configs**: the canonical `.golangci.yml` (minimal v2 linter set:
  errcheck, govet, ineffassign, staticcheck, unused, plus the family-wide
  errcheck Close exclusions: `(io.Closer).Close`, `ResponseWriter.Write`,
  `(*database/sql.Rows).Close`, `(io/fs.File).Close`, `(*os.File).Close`)
  lives in the workspace repo and is synced into each service. Adding a
  linter/exclusion requires a comment explaining why, and a deviation must
  be registered below.

## Documentation conventions

- **ADR**: decisions that shape a service live in its `docs/adr/NNN-*.md`
  (numbered, never renumbered): status header (accepted/implemented, date,
  pending items), context → decision → consequences, links to sources.
  Follow the repo's documentation language (medical-card's ADRs are Russian).
- **Plans vs ADRs**: an implementation plan (task checklists, code blocks,
  execution records) is not an ADR. When a plan is executed, extract its
  decisions into ADRs in the owning service and move the plan to that
  service's `docs/plans/archive/` with an archive banner (origin, execution
  status, pending items, ADR links). Execution records and runbooks in the
  archive remain authoritative history.
- **PRD and specs** stay in the product repo they describe (e.g.
  baby-terminal keeps its PRD and MVP spec); cross-service history lives
  with the code.

## Exceptions (documented deviations)

- `miranda`: richer lint set (bodyclose, gocritic, gocyclo 30,
  revive-exported); `check` additionally runs vulncheck + cross-repo
  integration tests (builds `../miranda-auth`).
- `miranda-auth`: extra `hashpw` make target; lint config follows the
  canonical.
- `miranda-llm`: library, not a service — no build/deploy targets; errcheck
  excludes only `(io.Closer).Close`.
- `miranda-code-execution-sandbox`: Docker for the untrusted-code runtime
  only; extra `docker-build`/`docker-test` targets; lint config follows the
  canonical.
- `miranda-stt` / `miranda-tts`: Wyoming TCP surface alongside (stt) or
  instead of (tts, partially) the MCP/HTTP pattern — protocol required by
  Home Assistant.
- `miranda-wakeword`: Python training pipeline, outside the Go toolchain
  policy; pins its own environment.

## Known cleanup backlog (updated 2026-12-12, after version alignment)

Resolved on 2026-12-12: Go directives/toolchain aligned family-wide
(`go 1.26.0` / `go1.27.5`); testify v1.12.1, sqlite v1.56.0, websocket
v1.8.15, x/crypto v0.60.0 aligned; miranda-llm tagged `v0.1.2` and all three
consumers re-pinned to the tag; diary and medical-card received the canonical
`.golangci.yml`; medical-card's local `go.work` removed; the family Close
exclusions promoted into the canonical config; first-ever lint pass on
medical-card cleaned up (6 mechanical fixes), sandbox errcheck cleanup
(best-effort `os.RemoveAll` made explicit).

Remaining, repo by repo:

- `miranda-medical-card`: no Makefile (quality gate is raw go build/vet/test).
- `miranda-stt`: `cmd/server` violates the naming rule; no README.
- `miranda-baby-terminal`: no CLAUDE.md yet (docs-only repo).
- `miranda-wakeword`: no pinned requirements file.
- `miranda-service-skeleton` CLAUDE.md references `../miranda_diary`
  (underscore); actual directory is `miranda-diary`.
- `design-system/` (workspace) is extracted but not yet consumed: wire
  miranda's web UI and the future baby-terminal PWA to its tokens/components.