# 2. Auth

**Note this is assumed that both services will be behind a single nginx**

We will use a reverse proxy which passes requests under `/api/` to the backend. Nginx trims `/api` (set in nginx conf), and we set `/api` as the root path in FastAPI so OpenAPI, the docs and other things work correctly.

```
location /api/ {
    proxy_pass http://backend:8000/;   # trailing slash trims /api
}

location / {
    proxy_pass http://frontend:3000;
}
```

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --root-path /api --forwarded-allow-ips="*"
```

## 2.1 Authentication methods

- Google auth and email + password; sign up, for now with no email verification.
- Sign in and set a JWT cookie. Use proper Pydantic schemas and custom errors, raise them if things fail, and convert them in one exception handler.

### 2.1.1 Sign up using email + password

`POST /auth/signup-using-password`

**Input:** email, password

- Alembic migration on the user table: make `password_hash` nullable, add `google_sub` (unique, nullable). No salt column; Argon2 adds a random salt itself.
- Lowercase the email; password → HMAC-SHA256 with pepper → Argon2 PasswordHasher.
- Create a JWT (`sub`, `iat`, `exp`), set it as cookie `sessionId` (HttpOnly, SameSite=Lax, Secure from config, Path=/), session TTL 7 days (use config).
- Frontend redirects user to `/new`.

**Responses:** 201 success; 409 already exists; 422 invalid input.

### 2.1.2 Sign up / sign in using Google (OpenID Connect)

`GET /auth/google/login`

- Redirect to Google using Authlib (needs `SessionMiddleware`); redirect URI from config, `http://localhost/api/auth/google` in development.

`GET /auth/google` (callback)

- Verify with Google, read `sub`, `email`, `email_verified` (reject if not verified).
- If a user with this `google_sub` exists, sign them in.
- Else if the email is already taken, redirect to `/signup?error=account_exists` (do not auto-link, it allows account pre-hijacking).
- Else create the user.
- Set the same `sessionId` cookie and redirect user to `/new`.

**Responses:** 303 success; 303 to `/signup?error=oauth_failed` on failure.

### 2.1.3 Sign in using password

`POST /auth/signin-using-password`

**Input:** email, password

- Verify email and password, set the same `sessionId` cookie.
- Frontend redirects user to `/new`.

**Responses:** 200 success; 401 invalid credentials (same generic error for unknown email, wrong password or Google-only account); 422 invalid input.

### 2.1.4 Auth check

- Backend: a `get_current_user` dependency on protected routes (instead of middleware) verifies the JWT in the cookie.
- Frontend: calls `GET /api/auth/me` and redirects to `/signup` on 401, because page requests never reach FastAPI.

**Responses:** 200 with id and email; 401 missing, invalid or expired cookie.

### 2.1.5 Logout

`POST /auth/logout`

- Clear the `sessionId` cookie.

## 2.2 Refresh token + short-lived JWT

Replaces the single 7-day JWT from 2.1.

**Cookies** (both HttpOnly, SameSite=Lax, Secure from config)

| Cookie | Content | Lifetime | Path |
|---|---|---|---|
| `sessionId` | JWT (`sub`, `sid`, `iat`, `exp`) | 10 minutes | `/` |
| `refreshToken` | `<sid>.<random secret>` | 7 days | `/api/auth/session` |

The [Path](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Set-Cookie) limits where the refresh cookie is sent. It is not a security boundary.

**Config:** access TTL, refresh TTL, max sessions `k`, grace period (10 seconds).

### 2.2.1 Sessions table
Alembic migration for a new `sessions` table:

* `id` (UUID, primary key, same as `sid`)
* `user_id` (foreign key, indexed)
* `token_hash`: SHA-256 of the current refresh secret
* `prev_hash` (nullable): hash of the previous secret
* `rotated_at` (nullable)
* `created_at`, `expires_at`
* `revoked_at` (nullable, null for an active session)

A session is active if `revoked_at` is null and `expires_at` is in the future. The raw secret is never stored. Expiry is fixed at 7 days from login and is not extended by refreshing.

### 2.2.2 Creating a session
Used by sign up, password sign in and the Google callback.

* Lock the user row, so parallel logins cannot exceed the limit.
* If the user already has `k` or more active sessions, revoke the least recently used ones (by `rotated_at`, else `created_at`) until fewer than `k` remain.
* Insert the new session and set both cookies.

Redirects and success responses stay the same as in 2.1.

### 2.2.3 Refresh
`POST /auth/session/refresh`
Input: `refreshToken` cookie

* Find the session by `sid` and lock its row.
* Reject if it does not exist, is revoked or has expired.
* Secret matches `token_hash`: [rotate](https://www.rfc-editor.org/rfc/rfc9700.html#section-4.14.2) the refresh token and set both cookies. The new cookie keeps the original expiry.
* Secret matches `prev_hash` within the [grace period](https://workos.com/docs/authkit/session-resilience): set only a new `sessionId`.
* Otherwise: treat it as [reuse](https://auth0.com/docs/secure/tokens/refresh-tokens/refresh-token-rotation), revoke the session and save this before returning the error.

Responses: 204 success; 401 missing, invalid, expired, revoked or reused token.

### 2.2.4 Auth check

* Backend: `get_current_user` verifies only the `sessionId` JWT. No session table lookup and no renewal. A JWT without `sid` is rejected.
* Frontend: on a 401 from a protected request, call refresh, then retry once. Parallel requests share one refresh call. If refresh fails, redirect to `/signup`.
* A 401 from password sign in does not trigger a refresh.

Responses of `GET /auth/me` stay the same as in 2.1.

### 2.2.5 Logout
`POST /auth/session/logout` (replaces `POST /auth/logout`)

* Read the `refreshToken` cookie, so logout works even if the JWT has expired.
* If its secret matches the session, set `revoked_at`.
* Clear both cookies, each with the same path it was set with.

Response: 204, even if the cookie is missing or invalid.

**Known limitation:** an already issued JWT stays valid for up to 10 minutes after logout, eviction or reuse detection.