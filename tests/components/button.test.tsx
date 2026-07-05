import { describe, expect, it, vi } from "vitest"
import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { Button } from "@/components/ui/button"

describe("<Button />", () => {
  it("renders children inside a real <button> by default", () => {
    render(<Button>Click me</Button>)
    const btn = screen.getByRole("button", { name: "Click me" })
    expect(btn.tagName).toBe("BUTTON")
  })

  it("fires onClick when activated", async () => {
    const onClick = vi.fn()
    render(<Button onClick={onClick}>Go</Button>)
    await userEvent.click(screen.getByRole("button", { name: "Go" }))
    expect(onClick).toHaveBeenCalledTimes(1)
  })

  it("suppresses clicks when disabled", async () => {
    const onClick = vi.fn()
    render(
      <Button disabled onClick={onClick}>
        Off
      </Button>
    )
    const btn = screen.getByRole("button", { name: "Off" })
    expect(btn).toBeDisabled()
    await userEvent.click(btn)
    expect(onClick).not.toHaveBeenCalled()
  })

  it("renders variant + size classes from cva", () => {
    render(
      <Button variant="destructive" size="lg">
        Danger
      </Button>
    )
    const btn = screen.getByRole("button", { name: "Danger" })
    expect(btn.className).toContain("bg-destructive")
    expect(btn.className).toContain("h-10")
  })

  it("with asChild renders the child element instead of a <button>", () => {
    render(
      <Button asChild>
        <a href="/home">Home</a>
      </Button>
    )
    const link = screen.getByRole("link", { name: "Home" })
    expect(link.tagName).toBe("A")
    expect(link).toHaveAttribute("href", "/home")
  })
})
