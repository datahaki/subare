// code by jph
package ch.alpine.subnet.lay.red;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.chq.DeterminateTensorQ;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;
import ch.alpine.tensor.red.Mean;

class MeanPoolingLayerTest {
  @Test
  void testVector() {
    Tensor x = RandomVariate.of(DiscreteUniformDistribution.of(-10, 10), 10);
    MeanPoolingLayer layer = new MeanPoolingLayer();
    Tensor tensor = layer.forward(x);
    assertEquals(tensor, Mean.of(x));
    layer.back(tensor);
  }

  @Test
  void testMatrix() {
    Tensor x = RandomVariate.of(DiscreteUniformDistribution.of(-10, 10), 3, 5);
    MeanPoolingLayer layer = new MeanPoolingLayer();
    Tensor tensor = layer.forward(x);
    assertEquals(tensor, Mean.of(x));
    layer.back(tensor);
  }

  @Test
  void testInSync() {
    NetLayer l1 = new DeprMeanPoolingLayer();
    NetLayer l2 = new MeanPoolingLayer();
    Tensor x = RandomVariate.of(NormalDistribution.standard(), 9, 7);
    Tensor y1 = l1.forward(x);
    Tensor y2 = l2.forward(x);
    Tolerance.CHOP.requireClose(y1, y2);
    Tensor b1 = l1.back(y1);
    Tensor b2 = l2.back(y2);
    Tolerance.CHOP.requireClose(b1, b2);
    DeterminateTensorQ.require(b1);
    DeterminateTensorQ.require(b2);
  }

  @Test
  void testInSyncBatch() {
    NetLayer l1 = new DeprMeanPoolingLayer();
    NetLayer l2 = new MeanPoolingLayer();
    Tensor x = RandomVariate.of(NormalDistribution.standard(), 9, 7, 3);
    Tensor y1 = l1.forwardBatch(x);
    Tensor y2 = l2.forwardBatch(x);
    Tolerance.CHOP.requireClose(y1, y2);
    Tensor b1 = l1.backBatch(y1);
    Tensor b2 = l2.backBatch(y2);
    Tolerance.CHOP.requireClose(b1, b2);
    DeterminateTensorQ.require(b1);
    DeterminateTensorQ.require(b2);
  }
}
