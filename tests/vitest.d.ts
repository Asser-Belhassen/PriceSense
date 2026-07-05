/**
 * Ambient type augmentation so TypeScript knows about the matchers we extend
 * into vitest at runtime (see tests/setup.ts).
 *
 * vitest-axe ships matcher implementations but doesn't auto-augment the
 * Vitest types, so we declare the shape here. Aligned with axe-core's
 * AxeResults type so error messages remain useful.
 */
import "vitest"
import type { AxeResults } from "axe-core"

interface AxeMatchers<R = unknown> {
  toHaveNoViolations(results?: AxeResults): R
}

declare module "vitest" {
  // eslint-disable-next-line @typescript-eslint/no-empty-object-type
  interface Assertion<T> extends AxeMatchers<T> {}
  // eslint-disable-next-line @typescript-eslint/no-empty-object-type
  interface AsymmetricMatchersContaining extends AxeMatchers {}
}
