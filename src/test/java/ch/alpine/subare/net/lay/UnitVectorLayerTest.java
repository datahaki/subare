// code by jph
package ch.alpine.subare.net.lay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Dimensions;

class UnitVectorLayerTest {
  @Test
  void test() {
    UnitVectorLayer unitVectorLayer = new UnitVectorLayer(3);
    Tensor y = unitVectorLayer.forward(Tensors.vector(0, 2, 1, 1, 1, 0));
    assertEquals(Dimensions.of(y), List.of(6, 3));
  }

  @Test
  void testBatch() {
    UnitVectorLayer unitVectorLayer = new UnitVectorLayer(3);
    Tensor y = unitVectorLayer.forwardBatch(Tensors.of( //
        Tensors.vector(0, 2, 1, 1, 1, 0), //
        Tensors.vector(2, 1, 1, 2, 1, 2)));
    assertEquals(Dimensions.of(y), List.of(2, 6, 3));
  }
}
