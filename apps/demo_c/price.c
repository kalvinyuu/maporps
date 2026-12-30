#include "price.h"

int shipping_fee(int total) {
  if (total < 0) return -1;
  if (total >= 100) return 0;
  return 5;
}
