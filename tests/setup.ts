import "@testing-library/jest-dom/vitest"
import * as axeMatchers from "vitest-axe/matchers"
import { afterEach, expect } from "vitest"
import { cleanup } from "@testing-library/react"

// Wire axe-core's matcher into Chai/vitest.
expect.extend(axeMatchers)

// React Testing Library leaks DOM between tests in the same file otherwise.
afterEach(() => {
  cleanup()
})
