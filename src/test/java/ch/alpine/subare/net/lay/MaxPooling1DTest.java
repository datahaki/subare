// code by jph
package ch.alpine.subare.net.lay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.mat.DiagonalMatrix;

class MaxPooling1DTest {
  @Test
  void test() {
    MaxPooling1D maxPooling1D = MaxPooling1D.of(3);
    Tensor y = maxPooling1D.forward(Tensors.vector(1, 4, -1));
    assertEquals(y, Tensors.vector(4));
    Tensor back = maxPooling1D.back(y);
    assertEquals(back, Tensors.vector(0, 4, 0));
  }

  @Test
  void testM() {
    MaxPooling1D maxPooling1D = MaxPooling1D.of(3);
    Tensor x = DiagonalMatrix.of(3, 2, 1);
    Tensor xP = x.copy();
    xP.set(Rational.HALF, 0, 1);
    Tensor y = maxPooling1D.forward(xP);
    IO.println(y);
    // assertEquals(y, Tensors.vector(4));
    Tensor back = maxPooling1D.back(y);
    IO.println(back);
    assertEquals(back, x);
  }
}
