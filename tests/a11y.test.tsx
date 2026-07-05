/**
 * Accessibility smoke tests using axe-core (via vitest-axe).
 *
 * These don't replace real audit tooling — axe will only catch violations
 * present in the rendered DOM. But they're a fast guardrail against
 * regressions in the core presentational pieces (buttons, error / loading
 * states, the things we render unconditionally).
 */
import { describe, expect, it } from "vitest"
import { render } from "@testing-library/react"
import { axe } from "vitest-axe"
import { NextIntlClientProvider } from "next-intl"

import { Button } from "@/components/ui/button"
import RootError from "@/app/error"
import enMessages from "@/messages/en.json"

function withIntl(node: React.ReactNode) {
  return (
    <NextIntlClientProvider locale="en" messages={enMessages}>
      {node}
    </NextIntlClientProvider>
  )
}

describe("a11y: <Button />", () => {
  it("default has no axe violations", async () => {
    const { container } = render(<Button>Click me</Button>)
    expect(await axe(container)).toHaveNoViolations()
  })

  it("disabled button still has no violations", async () => {
    const { container } = render(<Button disabled>Off</Button>)
    expect(await axe(container)).toHaveNoViolations()
  })

  it("asChild link variant has no violations", async () => {
    const { container } = render(
      <Button asChild>
        <a href="/home">Home</a>
      </Button>
    )
    expect(await axe(container)).toHaveNoViolations()
  })
})

describe("a11y: <RootError />", () => {
  it("renders a heading + button without violations", async () => {
    const { container } = render(
      withIntl(<RootError error={new Error("boom")} reset={() => {}} />)
    )
    expect(await axe(container)).toHaveNoViolations()
  })
})
