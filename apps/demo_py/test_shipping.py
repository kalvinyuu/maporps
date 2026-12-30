import unittest

from shipping import clamp_discount, shipping_fee


class TestShipping(unittest.TestCase):
    def test_fee_free_over_threshold(self):
        self.assertEqual(shipping_fee(150), 0)

    def test_fee_below_threshold(self):
        self.assertEqual(shipping_fee(20), 5)

    def test_negative_total_rejected(self):
        with self.assertRaises(ValueError):
            shipping_fee(-1)

    def test_boundaries(self):
        self.assertEqual(shipping_fee(0), 5)
        self.assertEqual(shipping_fee(100), 0)

    def test_discount(self):
        self.assertEqual(clamp_discount(20, 100), 80)
        self.assertEqual(clamp_discount(0, 100), 100)
        self.assertEqual(clamp_discount(100, 100), 0)

    def test_discount_rejects_high_pct(self):
        with self.assertRaises(ValueError):
            clamp_discount(150, 100)


if __name__ == "__main__":
    unittest.main()
