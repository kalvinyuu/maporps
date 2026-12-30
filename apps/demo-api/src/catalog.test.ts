import { describe, expect, test } from "bun:test"
import { applyDiscount, pageRange, slugify, stockLabel } from "./catalog"

describe("catalog", () => {
  test("slugify basic", () => {
    expect(slugify("Blue Mug")).toBe("blue-mug")
  })
  test("slugify strips trailing punctuation", () => {
    expect(slugify("Blue Mug!")).toBe("blue-mug")
  })
  test("applyDiscount normal", () => {
    expect(applyDiscount(1000, 20)).toBe(800)
  })
  test("applyDiscount rounds half up", () => {
    expect(applyDiscount(995, 10)).toBe(896)
  })
  test("applyDiscount rejects a bad percent", () => {
    expect(() => applyDiscount(1000, 150)).toThrow()
    expect(() => applyDiscount(1000, -1)).toThrow()
    expect(() => applyDiscount(-1, 10)).toThrow()
  })
  test("applyDiscount accepts the boundaries", () => {
    expect(applyDiscount(1000, 100)).toBe(0)
    expect(applyDiscount(1000, 0)).toBe(1000)
    expect(applyDiscount(0, 10)).toBe(0)
  })
  test("stockLabel out and in", () => {
    expect(stockLabel(0)).toBe("out of stock")
    expect(stockLabel(10)).toBe("in stock")
    expect(stockLabel(3)).toBe("low stock")
    expect(stockLabel(5)).toBe("in stock")
  })
  test("pageRange normal", () => {
    expect(pageRange(25, 2, 10)).toEqual([10, 20])
  })
})
