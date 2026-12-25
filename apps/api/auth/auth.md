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

### 2.1 Authentication methods

- Google auth and email + password; sign up, for now with no email verification.
- Sign in and set a JWT cookie. Use proper Pydantic schemas and custom errors, raise them if things fail, and convert them in one exception handler.

#### 2.1.1 Sign up using email + password

`POST /auth/signup-using-password`

**Input:** email, password

- Alembic migration on the user table: make `password_hash` nullable, add `google_sub` (unique, nullable). No salt column; Argon2 adds a random salt itself.
- Lowercase the email; password → HMAC-SHA256 with pepper → Argon2 PasswordHasher.
- Create a JWT (`sub`, `iat`, `exp`), set it as cookie `sessionId` (HttpOnly, SameSite=Lax, Secure from config, Path=/), session TTL 7 days (use config).
- Frontend redirects user to `/new`.

**Responses:** 201 success; 409 already exists; 422 invalid input.

#### 2.1.2 Sign up / sign in using Google (OpenID Connect)

`GET /auth/google/login`

- Redirect to Google using Authlib (needs `SessionMiddleware`); redirect URI from config, `http://localhost/api/auth/google` in development.

`GET /auth/google` (callback)

- Verify with Google, read `sub`, `email`, `email_verified` (reject if not verified).
- If a user with this `google_sub` exists, sign them in.
- Else if the email is already taken, redirect to `/signup?error=account_exists` (do not auto-link, it allows account pre-hijacking).
- Else create the user.
- Set the same `sessionId` cookie and redirect user to `/new`.

**Responses:** 303 success; 303 to `/signup?error=oauth_failed` on failure.

#### 2.1.3 Sign in using password

`POST /auth/signin-using-password`

**Input:** email, password

- Verify email and password, set the same `sessionId` cookie.
- Frontend redirects user to `/new`.

**Responses:** 200 success; 401 invalid credentials (same generic error for unknown email, wrong password or Google-only account); 422 invalid input.

#### 2.1.4 Auth check

- Backend: a `get_current_user` dependency on protected routes (instead of middleware) verifies the JWT in the cookie.
- Frontend: calls `GET /api/auth/me` and redirects to `/signup` on 401, because page requests never reach FastAPI.

**Responses:** 200 with id and email; 401 missing, invalid or expired cookie.

#### 2.1.5 Logout

`POST /auth/logout`

- Clear the `sessionId` cookie.

**Note:** Currently, logging out only clears the `sessionId` cookie on the client, so an existing JWT remains valid until its `exp` expires if replayed. This will be solved using a short-lived access token + refresh token approach (revoking the refresh token on logout).

**Response:** 204.