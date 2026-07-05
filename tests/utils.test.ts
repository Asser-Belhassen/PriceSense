import { describe, expect, it } from "vitest"
import { cn } from "@/lib/utils"

describe("cn (className merge)", () => {
  it("joins truthy class names", () => {
    expect(cn("a", "b")).toBe("a b")
  })

  it("drops falsy values", () => {
    const drop = false as const
    expect(cn("a", drop && "b", null, undefined, "c")).toBe("a c")
  })

  it("dedupes tailwind classes via twMerge (last wins)", () => {
    // twMerge should collapse conflicting padding utilities.
    expect(cn("p-2", "p-4")).toBe("p-4")
  })
})
