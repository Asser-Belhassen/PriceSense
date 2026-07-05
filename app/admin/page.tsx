"use client"

import { useEffect, useState } from "react"
import { useRouter } from "next/navigation"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { useAuthStore } from "@/lib/store"

type AdminStats = {
  total_users: number
  redis_keys: number
  qdrant_collections: number
  thompson_products_tracked: number
}

export default function AdminPage() {
  const router = useRouter()
  const { user } = useAuthStore()
  const [stats, setStats] = useState<AdminStats | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  // Front-end guard. The real check is the 403 the backend returns; this
  // just spares a network round-trip for obviously wrong navigations.
  useEffect(() => {
    if (user && (user as { role?: string }).role !== "admin") {
      router.replace("/")
    }
  }, [user, router])

  useEffect(() => {
    let cancelled = false
    async function load() {
      try {
        const r = await fetch("/api/admin/stats", { credentials: "include" })
        if (r.status === 401) {
          router.replace("/")
          return
        }
        if (r.status === 403) {
          setError("Admin role required.")
          return
        }
        if (!r.ok) {
          setError(`Server returned ${r.status}`)
          return
        }
        const body = (await r.json()) as AdminStats
        if (!cancelled) setStats(body)
      } catch (e: unknown) {
        if (!cancelled) setError(e instanceof Error ? e.message : "Failed to load")
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    load()
    return () => {
      cancelled = true
    }
  }, [router])

  if (loading) {
    return (
      <div className="mx-auto max-w-4xl p-6">
        <p className="text-sm text-muted-foreground">Loading admin stats…</p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="mx-auto max-w-4xl p-6">
        <Card>
          <CardContent className="p-6">
            <h1 className="mb-2 text-xl font-semibold">Admin</h1>
            <p className="text-sm text-destructive">{error}</p>
            <Button variant="outline" className="mt-4" onClick={() => router.replace("/")}>
              Back to home
            </Button>
          </CardContent>
        </Card>
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-4xl p-6">
      <h1 className="mb-6 text-2xl font-semibold">Operational Dashboard</h1>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Total users" value={stats?.total_users ?? 0} />
        <Stat label="Redis keys" value={stats?.redis_keys ?? 0} />
        <Stat label="Qdrant collections" value={stats?.qdrant_collections ?? 0} />
        <Stat label="Thompson products" value={stats?.thompson_products_tracked ?? 0} />
      </div>

      <p className="mt-6 text-xs text-muted-foreground">
        Mutations live on a separate, audited route. Use the API directly for now —
        UI for resets and promotions will land in a follow-up.
      </p>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: number }) {
  return (
    <Card>
      <CardContent className="p-4">
        <p className="text-xs uppercase tracking-wider text-muted-foreground">{label}</p>
        <p className="mt-1 font-mono text-2xl font-semibold">{value.toLocaleString()}</p>
      </CardContent>
    </Card>
  )
}
