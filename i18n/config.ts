/**
 * i18n config — keep small. Adding a new locale takes two changes:
 *   1) Append the code to LOCALES below.
 *   2) Create messages/<code>.json.
 *
 * The current routes are NOT yet locale-prefixed (no /en /fr in the URL).
 * Treat this as a translation-only scaffolding rollout; if we later need
 * locale-routed pages, move to next-intl's middleware-based routing.
 */
export const LOCALES = ["en", "fr"] as const
export type Locale = (typeof LOCALES)[number]

export const DEFAULT_LOCALE: Locale = "en"

export function isLocale(value: string): value is Locale {
  return (LOCALES as readonly string[]).includes(value)
}
