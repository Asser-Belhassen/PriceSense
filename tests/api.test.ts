import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import {
  APIError,
  AuthError,
  NetworkError,
  authApi,
  getAccessToken,
  interactionApi,
  setAccessToken,
} from "@/lib/api"

const originalFetch = global.fetch

function mockFetch(impl: (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>) {
  global.fetch = vi.fn(impl) as unknown as typeof fetch
}

function jsonResponse(body: unknown, init: ResponseInit = {}) {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
    ...init,
  })
}

beforeEach(() => {
  setAccessToken(null)
})

afterEach(() => {
  global.fetch = originalFetch
  vi.restoreAllMocks()
})

describe("error classes", () => {
  it("APIError preserves status, code, and details", () => {
    const err = new APIError("nope", 403, "FORBIDDEN", { hint: "x" })
    expect(err.name).toBe("APIError")
    expect(err.statusCode).toBe(403)
    expect(err.errorCode).toBe("FORBIDDEN")
    expect(err.details).toEqual({ hint: "x" })
  })

  it("AuthError defaults to 401", () => {
    expect(new AuthError().statusCode).toBe(401)
  })

  it("NetworkError carries a default message", () => {
    expect(new NetworkError().message).toMatch(/network|connection/i)
  })
})

describe("token storage", () => {
  it("setAccessToken / getAccessToken round-trip", () => {
    setAccessToken("abc.def.ghi")
    expect(getAccessToken()).toBe("abc.def.ghi")
    setAccessToken(null)
    expect(getAccessToken()).toBeNull()
  })
})

describe("authApi.login", () => {
  it("stores the access token returned by the server", async () => {
    mockFetch(async () => jsonResponse({ access_token: "JWT-1", user: { id: 1 } }))
    const out = await authApi.login({ email: "a@b.c", password: "x" })
    expect(out.access_token).toBe("JWT-1")
    expect(getAccessToken()).toBe("JWT-1")
  })

  it("does not set a token when the response omits one", async () => {
    mockFetch(async () => jsonResponse({ user: { id: 1 } }))
    await authApi.login({ email: "a@b.c", password: "x" })
    expect(getAccessToken()).toBeNull()
  })
})

describe("authApi.logout", () => {
  it("clears the token even when the network call fails", async () => {
    setAccessToken("JWT-2")
    mockFetch(async () => {
      throw new TypeError("fetch failed: ECONNREFUSED")
    })
    await expect(authApi.logout()).rejects.toBeInstanceOf(NetworkError)
    expect(getAccessToken()).toBeNull()
  })
})

describe("apiFetch error handling (via interactionApi.track)", () => {
  it("throws APIError with the server-provided code on non-2xx JSON", async () => {
    mockFetch(async () =>
      jsonResponse(
        { message: "bad request", error_code: "BAD_INPUT" },
        { status: 400 }
      )
    )
    await expect(
      interactionApi.track({ user_id: "u1", product_id: "p1", action: "view" })
    ).rejects.toMatchObject({
      name: "APIError",
      statusCode: 400,
      errorCode: "BAD_INPUT",
    })
  })

  it("wraps TypeError('fetch') as NetworkError", async () => {
    mockFetch(async () => {
      throw new TypeError("Failed to fetch")
    })
    await expect(
      interactionApi.track({ user_id: "u1", product_id: "p1", action: "view" })
    ).rejects.toBeInstanceOf(NetworkError)
  })

  it("attaches Authorization header when a token is set", async () => {
    setAccessToken("JWT-X")
    const seen: Headers[] = []
    mockFetch(async (_url, init) => {
      seen.push(new Headers(init?.headers))
      return jsonResponse({ ok: true })
    })
    await interactionApi.track({ user_id: "u1", product_id: "p1", action: "view" })
    expect(seen[0].get("Authorization")).toBe("Bearer JWT-X")
  })

  it("returns null on 204 No Content", async () => {
    mockFetch(
      async () => new Response(null, { status: 204 })
    )
    const out = await interactionApi.track({
      user_id: "u1",
      product_id: "p1",
      action: "view",
    })
    expect(out).toBeNull()
  })
})
