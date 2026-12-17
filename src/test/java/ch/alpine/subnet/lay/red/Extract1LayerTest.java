// code by jph
package ch.alpine.subnet.lay.red;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

class Extract1LayerTest {
  @Test
  void test() {
    Tensor x = Tensors.fromString("{{3,0},{0,1},{9,0}}");
    NetLayer netLayer = new Extract1Layer(0);
    Tensor y = netLayer.forward(x);
    assertEquals(y, Tensors.vector(3, 0, 9));
  }
}
