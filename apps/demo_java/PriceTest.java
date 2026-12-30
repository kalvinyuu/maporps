public class PriceTest {
  static int fails = 0;

  static void check(boolean condition, String label) {
    if (!condition) {
      System.out.println("FAIL " + label);
      fails++;
    }
  }

  public static void main(String[] args) {
    check(Price.shippingFee(150) == 0, "fee(150) == 0");
    check(Price.shippingFee(20) == 5, "fee(20) == 5");
    check(Price.shippingFee(-1) == -1, "fee(-1) == -1");
    check(Price.shippingFee(0) == 5, "fee(0) == 5");
    check(Price.shippingFee(100) == 0, "fee(100) == 0");
    if (fails > 0) System.exit(1);
    System.out.println("ok");
  }
}
