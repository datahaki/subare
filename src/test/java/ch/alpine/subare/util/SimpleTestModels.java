// code by jph
package ch.alpine.subare.util;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.chq.ExactScalarQ;
import ch.alpine.tensor.sca.Chop;

public enum SimpleTestModels {
  ;
  public static void checkExact(DiscreteQsa qsa) {
    Scalar value_s0_a1 = qsa.value(RealScalar.ZERO, RealScalar.ONE);
    assertEquals(value_s0_a1, RealScalar.of(3));
    assertTrue(ExactScalarQ.of(value_s0_a1));
    Scalar value_s1_a1 = qsa.value(RealScalar.ONE, RealScalar.ONE);
    assertEquals(value_s1_a1, RealScalar.ONE);
    assertTrue(ExactScalarQ.of(value_s1_a1));
    Scalar value_s2_a0 = qsa.value(RealScalar.of(2), RealScalar.ZERO);
    assertEquals(value_s2_a0, RealScalar.ZERO);
    assertTrue(ExactScalarQ.of(value_s2_a0));
  }

  public static void checkExactNumeric(DiscreteQsa qsa) {
    Scalar value_s0_a1 = qsa.value(RealScalar.ZERO, RealScalar.ONE);
    assertEquals(value_s0_a1, RealScalar.of(3));
    Scalar value_s1_a1 = qsa.value(RealScalar.ONE, RealScalar.ONE);
    assertEquals(value_s1_a1, RealScalar.ONE);
    Scalar value_s2_a0 = qsa.value(RealScalar.of(2), RealScalar.ZERO);
    assertEquals(value_s2_a0, RealScalar.ZERO);
  }

  public static void checkClose(DiscreteQsa qsa) {
    Scalar value_s0_a1 = qsa.value(RealScalar.ZERO, RealScalar.ONE);
    Scalar value_s1_a1 = qsa.value(RealScalar.ONE, RealScalar.ONE);
    Scalar value_s2_a0 = qsa.value(RealScalar.of(2), RealScalar.ZERO);
    assertEquals(value_s1_a1, RealScalar.ONE);
    assertEquals(value_s2_a0, RealScalar.ZERO);
    Chop CHOP_3 = Chop._03;
    if (!CHOP_3.isClose(value_s0_a1, RealScalar.of(3))) {
      DiscreteUtils.print(qsa);
      fail();
    }
  }
}
