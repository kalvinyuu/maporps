def shipping_fee(total):
    if total < 0:
        raise ValueError("negative total")
    if total >= 100:
        return 0
    return 5


def clamp_discount(pct, price):
    if pct < 0 or pct > 100:
        raise ValueError("bad pct")
    return round(price * (1 - pct / 100), 2)
