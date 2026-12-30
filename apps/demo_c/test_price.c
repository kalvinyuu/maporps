#include <stdio.h>
#include "price.h"

static int fails = 0;

#define CHECK(cond)                                                      \
  do {                                                                   \
    if (!(cond)) {                                                       \
      printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond);              \
      fails++;                                                           \
    }                                                                    \
  } while (0)

int main(void) {
  CHECK(shipping_fee(150) == 0);
  CHECK(shipping_fee(20) == 5);
  CHECK(shipping_fee(-1) == -1);
  CHECK(shipping_fee(0) == 5);
  CHECK(shipping_fee(100) == 0);
  if (fails) return 1;
  printf("ok\n");
  return 0;
}
