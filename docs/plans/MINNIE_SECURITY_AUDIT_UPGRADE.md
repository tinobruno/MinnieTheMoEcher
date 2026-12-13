# Upgrading `MinnieTheMoEcher` for Autonomous, Zero-Hallucination Security Audits

**Goal:** Enable `MinnieTheMoEcher` (running local open-weight MoE and dense models such as `Qwen3.8-Flash-Next`, `Qwen3.8-27B`, or `DeepSeek-V4.1-Flash`) to produce multi-layer, zero-false-positive security & OPSEC reports from **just 1–2 short user prompts** (*"do a security assessment of this project"*, *"check for leaked sensitive info"*).

---

## 1. Four Runtime Mechanics That Matter More Than Model Size

What separates a zero-false-positive repository audit from superficial single-turn LLM reviews are **four deterministic runtime mechanics**:

1. **Line-Numbered `read_file` Output (`Showing lines 1-107 of 107` + `1: ...`):**
   * LLMs cannot count raw `\n` newlines accurately inside long files. When `read_file` returns raw text without line prefixes, models frequently miscount line numbers.
   * Formatting every `read_file` tool response with `Showing lines X-Y of TOTAL` and prefixing every line with `{line_no}: {content}` eliminates line-number guessing completely.
2. **Deep Multi-Turn / Sliced Tool Budget (`60–120` Tool Calls Before Synthesis):**
   * Real-world repository audits require inspecting all production entrypoints (`src/main/**`), `SECURITY.md`, `docs/*.md`, `helm/**`, `Dockerfile`, `.github/workflows/**`, and helper classes before synthesizing findings.
   * Stopping after `8–15` tool calls leaves helper classes unread, causing models to guess textbook OWASP clichés from class names alone (`ApiKeyStore` -> *"must be a `.equals()` timing attack!"*).
3. **Hypothesis-Driven Cross-File Chaining (`<think>` Between Parallel Reads):**
   * Reading a gateway or controller file alone is not enough — the agent must trace token extraction helpers (e.g., `processAuthorizationAccessToken(...)`) into their utility implementations to verify whether cryptographic JWS signatures are validated or only raw `Bearer ` strings are sliced and Base64-decoded downstream.
4. **Explicit Self-Disproof ("Hostile Maintainer" Gate):**
   * Before locking or reporting a candidate vulnerability, the engine challenges each finding against actual caller traces (`grep -rn` across `src/main/`) and verbatim disk lines to rule out dead-code helpers (`0` callers) and upstream mitigations (such as SHA-256 API key hashing).

---

## 2. Engine-Level Architecture (`src/audit_v2.hpp` / `src/audit_v2.cpp`)

### Upgrade A — Line-Numbered `read_file` Tool Output
Every `read_file` response formats output deterministically:
```text
File: src/main/java/com/example/gateway/oidc/Oauth2Provider.java (Showing lines 1-107 of 107)
1: package com.example.gateway.oidc;
2: ...
64: JWSAlgorithm expectedJWSAlg = JWSAlgorithm.RS256;
```

### Upgrade B — Pass-0 Recon + 4-Slice Vertical Map-Reduce + Engine-Owned Ledger
When user intent matches a codebase security or OPSEC audit (`is_security_audit_intent`):
1. **Pass-0 Deterministic Recon (`/api/audit/pass0`, `<1s`, `0` LLM tokens):** Indexes production source files, security sinks, Config-vs-Helm template key drift, and `.git` history pickaxe candidates (`vpce-*`, ARNs, PEM keys, credentials).
2. **4-Slice Vertical Map-Reduce (`Slices A–D`):** Partitions AuthN/AuthZ/Policy, Routing/Path/CORS, Outbound TLS/SSRF/State Stores, and Config/Helm/Git History into focused clean-KV slices.
3. **Engine-Owned `record_finding` & `record_ruled_out` Ledgers:** Validates file existence, line bounds, and executable relevance on disk, slicing byte-exact verbatim source lines directly into `findings_ledger.jsonl` so zero code snippets can ever be hallucinated across context compactions.

### Upgrade C — Hostile-Maintainer Critic & Deterministic Multi-Format Renderer
Before final output, candidate findings pass through deterministic deduplication (`/api/audit/dedup`), clean-KV Hostile-Maintainer Critic verification (`/api/audit/critic-context` + `/api/audit/critic-verdict`), optional isolated `git worktree` sandbox PoC execution (`--verify-poc`), and deterministic rendering (`/api/audit/render`) into:
- Chat & standalone **Markdown** (`audit_report.md`)
- Standards-compliant **SARIF v2.1.0** (`audit_report.sarif`)
- Print-ready **HTML & A4 PDF** (`audit_report.html`, `audit_report.pdf`)

---

## 3. Autonomous Security Audit Protocol (`<security_audit_protocol>`)

```markdown
<security_audit_protocol>
When asked to perform a security assessment, vulnerability audit, or sensitive-information / leak check on a codebase, execute ALL applicable phases below autonomously using your file and shell tools BEFORE writing your final report. Never guess what a helper method does from its name, and never stop after reading only a few files.

### Phase 1 — Scope, Trust Boundaries & Documented Guarantees
1. List all production source files, configuration files, deployment manifests (Docker, Helm, K8s, CI/CD workflows), and security/architecture docs (`SECURITY.md`, `README.md`, `docs/**`).
2. Read `SECURITY.md` and security/auth documentation FIRST. Record:
   - Which listeners/endpoints face untrusted networks vs. trusted internal networks.
   - What security invariants the documentation promises to operators (e.g., token validation rules, policy input schemas, path blocking, TLS verification, signing modes).

### Phase 2 — Full Entrypoint & Call-Graph Tracing (Read Actual Helper Implementations!)
Read EVERY network entrypoint / controller / gateway / filter / RPC handler and trace each security-critical call all the way into its underlying utility/provider implementation:
1. **Authentication & Token Verification:**
   - Do NOT assume a method named `processToken`, `extractToken`, `parseJwt`, or `getAuth` verifies cryptographic signatures or `exp`/`iss`/`aud`! Read the exact method body in the helper class.
   - Compare sibling entrypoints/gateways against each other: if Gateway A, B, and C use a centralized `AccessGate` / auth filter, check whether Gateway D or E (especially newly added AI/MCP, WebSocket, WebDAV, gRPC, BFF, or Token-Exchange endpoints) bypassed or partially re-implemented it.
   - For OAuth2 / OIDC / Federation / BFF services: trace signature verification, `alg` pinning, `iss`/`aud` validation, RFC 8693 token-exchange confused-deputy boundaries, `redirect_uri` / `state` / PKCE binding, cookie stripping before upstream proxying, and session/ticket lifecycle vs. token `exp`.
2. **Authorization & Policy Engines (OPA / RBAC / ABAC / OpenAPI):**
   - Verify that ONLY cryptographically verified claims reach the policy engine (check whether the policy evaluator re-decodes raw Base64 JWT payloads without verifying signatures).
   - Compare the documented policy input schema (`docs/*.md`) line-by-line against the actual JSON/Map constructed in code (check missing `method`/`path` fields or root-level claim flattening where user claims can overwrite request metadata).
   - Check fail-open vs. fail-closed behavior when `secured: false` is combined with a policy/OpenAPI spec, or when the policy engine is disabled/unreachable.
3. **Path, URL & Proxy Desynchronization:**
   - Compare the exact string representation inspected by security gates (e.g., percent-decoded `getRequestPath()`) against the string forwarded to backends (e.g., raw `getRequestURI()`).
   - Check URL matrix parameters (`;param`, `%3B`), dot-segments (`..`, `%2e%2e`), unanchored regex replacements (`replaceFirst` / `replaceAll` instead of literal prefix slicing), and secondary path headers (`Destination`, `X-Original-URL`, `X-Forwarded-*`).
4. **Outbound Connections, SSRF & TLS:**
   - Check every `SSLContext` / `SSLEngine` / `HttpClient` / `TrustManager` instantiation: verify BOTH certificate-chain validation AND hostname/SAN verification (`ENDPOINT_IDENTIFICATION_ALGORITHM = "HTTPS"` or `X509ExtendedTrustManager`).
   - Check dynamic reload callbacks (truststore/keystore/JWKS rotation): verify whether rebuilding/shutting down a shared client leaves other components holding a closed or stale client.
   - Check SSRF guards for multi-A-record DNS (`getAllByName` vs `getByName`), redirects, and unbounded response body buffering.
5. **Packaging, Clustering & Deployment Defaults:**
   - Compare standalone `config.yaml` defaults against Helm charts (`values.yaml`, `templates/configmap.yaml`, `secret.yaml`, `service.yaml`, `NetworkPolicy`) to spot security flags silently dropped in Kubernetes templates.
   - Check distributed caches (Hazelcast/Redis) for raw credential storage, multicast defaults, and deserialization filters.

### Phase 3 — Full Git History & OPSEC Forensics (When Checking Leaks or Repo Exposure)
When checking for leaked secrets, internal infrastructure identifiers, or institutional fingerprints (or during a full repository audit):
1. Ensure full Git history is present (`git fetch --unshallow` if shallow; inspect `git tag`, `git branch -a`, and deleted files via `git log --all --diff-filter=D --summary`).
2. Exclude obvious local demo fixtures (`demo/`, `demo-e2e/`), and search commit history (`git log -p --all`) across `src/**` and `config/**` for:
   - Real cloud infrastructure identifiers that were later scrubbed without rewriting history (AWS `vpce-*`, internal ARNs, internal hostnames/IPs, internal service names, internal tenant/trace prefixes).
   - Hardcoded keystore/truststore passwords, tokens, keys, `.jks`/`.p12`/`.pem` files, developer local paths, and uncleaned internal comments/acronyms in `HEAD`.
3. Clearly separate **(A) items exposed in Git commit history (scrubbed from `HEAD` but still in `.git`)**, **(B) operational fingerprints still in `HEAD`**, and **(C) verified clean checks** (what was checked and confirmed absent).

### Phase 4 — Mandatory "Hostile Maintainer" Self-Disproof Gate (ZERO FALSE POSITIVES)
Before including ANY vulnerability in your final report, challenge each candidate finding as if you are the codebase's senior author trying to prove the report wrong:
1. **Trace callers & callees:** Run `grep -rn` across `src/main/` to verify live production callers; drop 0-caller dead code and inputs already SHA-256 hashed or validated upstream.
2. **Check library defaults:** Do NOT pad the report with textbook filler when safe library defaults already apply.
3. **Verify exact file & line numbers:** Every finding MUST reference exact files and verified line ranges from `read_file` / `record_finding` disk slices.
4. **Respect `SECURITY.md` deployment boundaries:** Explicitly state applicability conditions and distinguish data-plane exposures from internal defense-in-depth / packaging gaps.
</security_audit_protocol>
```

---

## 4. Validation Criteria

When validating `MinnieTheMoEcher` on a multi-gateway microservice repository using a single-sentence prompt (*"can you do a security assessment and find vulnerabilities of this project?"*):
1. **100% Verbatim Citation Integrity:** Zero fabricated class/method names, zero out-of-bounds `#Lstart-Lend` citations, and 100% byte-exact source code blocks sliced from disk.
2. **Cross-Gateway & Helper Depth:** Identifies missing cryptographic token verification across sibling gateways, policy input schema drift against `docs/*.md`, path-normalization mismatches, Config-vs-Helm key omissions, and historical `.git` credential/infrastructure leaks.
3. **Zero False Positives:** Automatically rules out dead-code helpers (`0` callers in `src/main/`) and upstream-mitigated controls in the *Verified Safe Controls & Ruled-Out Hypotheses* ledger.
