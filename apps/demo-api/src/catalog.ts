export function slugify(text: string): string {
  return text
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
}

export function applyDiscount(cents: number, pct: number): number {
  if (cents < 0 || pct < 0 || pct > 100) {
    throw new Error("invalid discount")
  }
  return Math.round(cents * (1 - pct / 100))
}

export function stockLabel(count: number): string {
  if (count <= 0) return "out of stock"
  if (count < 5) return "low stock"
  return "in stock"
}

export function pageRange(total: number, page: number, size: number): [number, number] {
  const start = (page - 1) * size
  return [Math.max(0, start), Math.min(total, start + size)]
}
