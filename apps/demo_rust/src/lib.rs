pub fn shipping_fee(total: i64) -> i64 {
    if total < 0 {
        return -1;
    }
    if total >= 100 {
        return 0;
    }
    5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_over_threshold() {
        assert_eq!(shipping_fee(150), 0);
    }

    #[test]
    fn fee_below_threshold() {
        assert_eq!(shipping_fee(20), 5);
    }

    #[test]
    fn negative_rejected() {
        assert_eq!(shipping_fee(-1), -1);
    }

    #[test]
    fn boundary_zero() {
        assert_eq!(shipping_fee(0), 5);
    }

    #[test]
    fn boundary_hundred() {
        assert_eq!(shipping_fee(100), 0);
    }
}
