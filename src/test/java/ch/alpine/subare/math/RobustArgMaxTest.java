// code by jph
package ch.alpine.subare.math;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.mat.HilbertMatrix;
import ch.alpine.tensor.sca.Chop;

class RobustArgMaxTest {
  @Test
  void testSimple() {
    Tensor tensor = Tensors.vector(-9, 0, 0.9999999, .3, 1, 0.9999999);
    RobustArgMax robustArgMax = new RobustArgMax(Chop._06);
    int index = robustArgMax.list(tensor).get(0);
    assertEquals(index, 2);
  }

  @Test
  void testOptions() {
    RobustArgMax robustArgMax = new RobustArgMax(Chop._04);
    List<Integer> list = robustArgMax.list(Tensors.vector(0, 0.99, 1, 1.00001, -3, 0.999999));
    assertEquals(list, Arrays.asList(2, 3, 5));
  }

  @Test
  void testFailMatrix() {
    RobustArgMax robustArgMax = new RobustArgMax(Chop._06);
    assertThrows(Exception.class, () -> robustArgMax.list(HilbertMatrix.of(3, 4)));
  }
  
  @Test
  void testMaxIsFair() {
    Tensor d = Tensors.vectorDouble(3, .3, 3, .6, 3);
    List<Integer> list = RobustArgMax.DEFAULT.list(d);
    assertEquals(list, List.of(0, 2, 4));
  }

  @Test
  void testInfty() {
    Tensor d = Tensors.of( //
        DoubleScalar.POSITIVE_INFINITY, RealScalar.ONE, //
        DoubleScalar.POSITIVE_INFINITY, DoubleScalar.POSITIVE_INFINITY);
    List<Integer> list = RobustArgMax.DEFAULT.list(d);
    assertEquals(list, Arrays.asList(0, 2, 3));
  }

  @Test
  void testEmptyFail() {
    assertEquals(RobustArgMax.DEFAULT.list(Tensors.unmodifiableEmpty()), List.of());
  }

}
