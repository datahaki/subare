// code by jph
package ch.alpine.subnet.lay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.awi.GlobalAveragePooling1D;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;
import ch.alpine.tensor.red.Mean;

class GlobalAveragePooling1DTest {
  @Test
  void testVector() {
    Tensor x = RandomVariate.of(DiscreteUniformDistribution.of(-10, 10), 10);
    GlobalAveragePooling1D layer = GlobalAveragePooling1D.of();
    Tensor tensor = layer.forward(x);
    assertEquals(tensor, Mean.of(x));
    layer.back(tensor);
  }

  @Test
  void testMatrix() {
    Tensor x = RandomVariate.of(DiscreteUniformDistribution.of(-10, 10), 3, 5);
    GlobalAveragePooling1D layer = GlobalAveragePooling1D.of();
    Tensor tensor = layer.forward(x);
    assertEquals(tensor, Mean.of(x));
    layer.back(tensor);
  }
}
