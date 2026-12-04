// code by jph
package ch.alpine.subnet.lay.sca;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.num.Pi;

class ScalingLayerTest {
  @Test
  void test() {
    ScalingLayer scalingLayer = new ScalingLayer(Pi.VALUE);
    ElementwiseLayerTest.check(scalingLayer);
  }
}
