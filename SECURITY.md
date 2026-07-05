# Security Policy

## Reporting a vulnerability

Please report security issues privately by emailing the maintainer (see git
log) rather than opening a public issue. Include:

- A description of the vulnerability and where you found it
- Reproduction steps or proof-of-concept
- Affected version / commit hash
- Your assessment of the impact (data loss, unauthorized access, DoS, etc.)

We aim to acknowledge within 72 hours and provide a remediation timeline.

## Supported versions

Only the `main` branch is currently supported. There are no LTS branches.

## Defensive features in place

- CORS allowlist with credential-aware degradation (see `core/config.py`).
- Request body size limit (`MAX_REQUEST_BODY_BYTES`, default 10 MB).
- Per-IP × per-path rate limit, with a Redis backend for multi-worker
  deployments (`RATE_LIMIT_BACKEND=redis`).
- Security headers wired into Next.js (`CSP`, `X-Frame-Options`, `HSTS`,
  `Referrer-Policy`, `Permissions-Policy`).
- Auth token stored in `sessionStorage` rather than `localStorage` — shorter
  lifetime, scoped to a single browser tab.
- Redis can be password-protected (`REDIS_PASSWORD`); Qdrant supports an
  `api-key` for HTTP auth (`QDRANT_API_KEY`).
- Optional Sentry integration for production error tracking.

## Known follow-ups (not yet implemented)

- **httpOnly cookie auth.** The frontend still reads the access token from
  `sessionStorage`, which means a successful XSS attack can exfiltrate it.
  Moving session state to httpOnly + Secure cookies set by the backend is
  the long-term fix.
- **Secret manager integration.** `.env` is the only supported secret store
  today. For production we recommend Vault / Doppler / AWS Secrets Manager
  with sidecar injection.
- **Internal-only metrics.** `/metrics` is currently exposed without auth.
  For public deployments, gate it behind a reverse-proxy ACL or a basic
  auth credential.

## Secret handling

- Never commit `.env` (only `.env.example`).
- The repo's `.gitignore` already excludes `.env`, `*.pem`, and
  `data/` snapshots.
- Pre-commit hooks (TODO) should run `detect-secrets` against staged
  changes.
