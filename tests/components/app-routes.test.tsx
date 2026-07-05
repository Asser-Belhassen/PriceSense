import { describe, expect, it, vi } from "vitest"
import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { NextIntlClientProvider } from "next-intl"
import enMessages from "@/messages/en.json"

import RootError from "@/app/error"

// next/link renders an <a> in jsdom; that's fine for the link assertions.
// NotFound and RootLoading are async Server Components — they call
// `getTranslations()` which only works in the Next.js server runtime, not in
// RTL/jsdom. The client component (RootError) below covers the translation
// integration; server-component rendering is exercised by `next build`.

function withIntl(node: React.ReactNode, locale = "en") {
  return (
    <NextIntlClientProvider locale={locale} messages={enMessages}>
      {node}
    </NextIntlClientProvider>
  )
}

describe("<RootError />", () => {
  it("displays the error message and calls reset() when the user retries", async () => {
    const reset = vi.fn()
    const err = Object.assign(new Error("boom"), { digest: "abc123" })
    render(withIntl(<RootError error={err} reset={reset} />))
    expect(screen.getByText("boom")).toBeInTheDocument()
    expect(screen.getByText(/digest:\s*abc123/i)).toBeInTheDocument()
    await userEvent.click(screen.getByRole("button", { name: /try again/i }))
    expect(reset).toHaveBeenCalledTimes(1)
  })

  it("falls back to a generic message when error.message is empty", () => {
    render(withIntl(<RootError error={new Error("")} reset={() => {}} />))
    expect(screen.getByText(/unexpected error/i)).toBeInTheDocument()
  })

  it("French locale shows translated strings", () => {
    const fr = {
      common: {
        somethingWentWrong: "Une erreur est survenue.",
        unexpectedError: "Une erreur inattendue s'est produite.",
        tryAgain: "Réessayer",
      },
    }
    render(
      <NextIntlClientProvider locale="fr" messages={fr}>
        <RootError error={new Error("")} reset={() => {}} />
      </NextIntlClientProvider>
    )
    expect(screen.getByText(/erreur inattendue/i)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /réessayer/i })).toBeInTheDocument()
  })
})
