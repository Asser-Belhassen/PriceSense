/**
 * Server-side locale resolver used by `getRequestConfig()` from next-intl.
 *
 * Resolution order:
 *   1) `NEXT_PUBLIC_LOCALE` env var (build-time override)
 *   2) `locale` cookie (set by client UI)
 *   3) `Accept-Language` header (parsed best-fit)
 *   4) DEFAULT_LOCALE
 */
import { cookies, headers } from "next/headers"
import { getRequestConfig } from "next-intl/server"
import { DEFAULT_LOCALE, isLocale, type Locale } from "./config"

async function resolveLocale(): Promise<Locale> {
  if (process.env.NEXT_PUBLIC_LOCALE && isLocale(process.env.NEXT_PUBLIC_LOCALE)) {
    return process.env.NEXT_PUBLIC_LOCALE
  }
  const c = await cookies()
  const cookieLocale = c.get("locale")?.value
  if (cookieLocale && isLocale(cookieLocale)) return cookieLocale

  const h = await headers()
  const accept = h.get("accept-language") || ""
  // best-fit: first comma-separated token's primary language tag
  const primary = accept.split(",")[0]?.split("-")[0]?.trim().toLowerCase()
  if (primary && isLocale(primary)) return primary

  return DEFAULT_LOCALE
}

export default getRequestConfig(async () => {
  const locale = await resolveLocale()
  const messages = (await import(`../messages/${locale}.json`)).default
  return { locale, messages }
})
