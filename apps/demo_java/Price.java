public class Price {
  public static int shippingFee(int total) {
    if (total < 0) return -1;
    if (total >= 100) return 0;
    return 5;
  }
}
