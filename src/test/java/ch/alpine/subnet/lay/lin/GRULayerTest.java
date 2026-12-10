// code by jph
package ch.alpine.subnet.lay.lin;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.lay.NetLayers;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.alg.ArrayQ;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.UniformDistribution;

class GRULayerTest {
  @Test
  void testForward() {
    GRULayer gruLayer = new GRULayer(3, 10);
    NetLayers.initialize(gruLayer);
    Tensor X = RandomVariate.of(UniformDistribution.unit(), 15, 7, 3);
    Tensor forwardBatch = gruLayer.forwardBatch(X);
    ArrayQ.require(forwardBatch);
    Tensor forwardEachs = TensorMap.of(gruLayer::forward, X);
    ArrayQ.require(forwardEachs);
    Tolerance.CHOP.requireClose(forwardBatch, forwardEachs);
  }

  @Test
  void testBack() {
    GRULayer gruLayer = new GRULayer(3, 10);
    NetLayers.initialize(gruLayer);
    Tensor X = RandomVariate.of(UniformDistribution.unit(), 1, 7, 3);
    Tensor forwardBatch = gruLayer.forwardBatch(X);
    Tensor G = gruLayer.backBatch(forwardBatch);
    Tensor ySingle = gruLayer.forward(X.get(0));
    Tensor g = gruLayer.back(ySingle);
    Tolerance.CHOP.requireClose(G.get(0), g);
  }
}
