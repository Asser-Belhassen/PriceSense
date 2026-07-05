import { getTranslations } from "next-intl/server"

export default async function RootLoading() {
  const t = await getTranslations("common")
  return (
    <div className="flex min-h-[60vh] items-center justify-center">
      <div className="flex flex-col items-center gap-3">
        <div
          role="status"
          aria-label={t("loading")}
          className="h-10 w-10 animate-spin rounded-full border-2 border-muted-foreground/30 border-t-foreground"
        />
        <p className="text-sm text-muted-foreground">{t("loading")}</p>
      </div>
    </div>
  )
}
