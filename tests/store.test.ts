import { beforeEach, describe, expect, it } from "vitest"
import { useAuthStore } from "@/lib/store"

beforeEach(() => {
  // Zustand stores keep state across tests in the same process; reset between
  // cases so each test starts from a known baseline.
  useAuthStore.getState().logout()
  useAuthStore.setState({ isLoading: false })
})

describe("useAuthStore", () => {
  it("starts logged out", () => {
    const s = useAuthStore.getState()
    expect(s.user).toBeNull()
    expect(s.isAuthenticated).toBe(false)
  })

  it("setUser flips isAuthenticated based on truthiness", () => {
    useAuthStore.getState().setUser({
      id: "u1",
      email: "a@b.c",
      name: "Test",
      role: "user",
      created_at: "2026-01-01",
      has_profile: true,
    })
    expect(useAuthStore.getState().isAuthenticated).toBe(true)
    expect(useAuthStore.getState().user?.email).toBe("a@b.c")

    useAuthStore.getState().setUser(null)
    expect(useAuthStore.getState().isAuthenticated).toBe(false)
    expect(useAuthStore.getState().user).toBeNull()
  })

  it("logout always clears user and auth flag", () => {
    useAuthStore.getState().setUser({
      id: "u1",
      email: "a@b.c",
      name: "Test",
      role: "user",
      created_at: "2026-01-01",
      has_profile: true,
    })
    useAuthStore.getState().logout()
    expect(useAuthStore.getState().user).toBeNull()
    expect(useAuthStore.getState().isAuthenticated).toBe(false)
  })

  it("setLoading toggles the loading flag without touching user", () => {
    useAuthStore.getState().setUser({
      id: "u1",
      email: "a@b.c",
      name: "Test",
      role: "user",
      created_at: "2026-01-01",
      has_profile: true,
    })
    useAuthStore.getState().setLoading(true)
    const s = useAuthStore.getState()
    expect(s.isLoading).toBe(true)
    expect(s.user?.id).toBe("u1")
  })
})
