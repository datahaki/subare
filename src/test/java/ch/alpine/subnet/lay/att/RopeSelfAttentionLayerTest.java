package ch.alpine.subnet.lay.att;

import java.util.Random;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.lay.NetLayers;
import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.chq.DeterminateTensorQ;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;

class RopeSelfAttentionLayerTest {
  @Test
  void test() {
    TrainableNetLayer l1 = SelfAttentionLayer.of(7, 20, false, false);
    TrainableNetLayer l2 = DeprSelfAttentionLayer.of(7, 20, false);
    NetLayers.initialize(l1, new Random(42));
    NetLayers.initialize(l2, new Random(42));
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
}
