"use client"

import { useEffect } from "react"
import { useTranslations } from "next-intl"
import { Button } from "@/components/ui/button"

export default function RootError({
  error,
  reset,
}: {
  error: Error & { digest?: string }
  reset: () => void
}) {
  const t = useTranslations("common")

  useEffect(() => {
    console.error("App error boundary:", error)
  }, [error])

  return (
    <div className="flex min-h-[60vh] flex-col items-center justify-center gap-4 px-4 text-center">
      <h2 className="text-2xl font-semibold">{t("somethingWentWrong")}</h2>
      <p className="max-w-md text-sm text-muted-foreground">
        {error.message || t("unexpectedError")}
      </p>
      {error.digest && (
        <p className="font-mono text-xs text-muted-foreground/70">
          digest: {error.digest}
        </p>
      )}
      <Button onClick={() => reset()}>{t("tryAgain")}</Button>
    </div>
  )
}
