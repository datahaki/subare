// code by jph
package ch.alpine.subnet.lay.att;

import java.util.Random;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import ch.alpine.subnet.lay.NetLayers;
import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.chq.DeterminateTensorQ;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;

class GroupedQueryAttentionLayerTest {
  @ParameterizedTest
  @ValueSource(booleans = { false, true })
  void testRopeInSync(boolean causal) {
    TrainableNetLayer l1 = GroupedQueryAttentionLayer.of(9, 2, 1, 8, causal, true);
    TrainableNetLayer l2 = RopeGroupedQueryAttentionLayer.of(9, 2, 1, 8, causal);
    NetLayers.initialize(l1, new Random(42));
    NetLayers.initialize(l2, new Random(42));
    Tensor x = RandomVariate.of(NormalDistribution.standard(), 11, 9);
    Tensor y1 = l1.forward(x);
    Tensor y2 = l2.forward(x);
    Tolerance.CHOP.requireClose(y1, y2);
    Tensor b1 = l1.back(y1);
    Tensor b2 = l2.back(y2);
    Tolerance.CHOP.requireClose(b1, b2);
    DeterminateTensorQ.require(b1);
    DeterminateTensorQ.require(b2);
  }

  @ParameterizedTest
  @ValueSource(booleans = { false, true })
  void testAsisInSync(boolean causal) {
    TrainableNetLayer l1 = GroupedQueryAttentionLayer.of(9, 2, 1, 8, causal, false);
    TrainableNetLayer l2 = DeprGroupedQueryAttentionLayer.of(9, 2, 1, 8, causal);
    NetLayers.initialize(l1, new Random(42));
    NetLayers.initialize(l2, new Random(42));
    Tensor x = RandomVariate.of(NormalDistribution.standard(), 11, 9);
    Tensor y1 = l1.forward(x);
    Tensor y2 = l2.forward(x);
    Tolerance.CHOP.requireClose(y1, y2);
    Tensor b1 = l1.back(y1);
    Tensor b2 = l2.back(y2);
    Tolerance.CHOP.requireClose(b1, b2);
    DeterminateTensorQ.require(b1);
    DeterminateTensorQ.require(b2);
  }

  @ParameterizedTest
  @ValueSource(booleans = { false, true })
  void testRopeInSyncBatch(boolean causal) {
    TrainableNetLayer l1 = GroupedQueryAttentionLayer.of(9, 2, 1, 8, causal, true);
    TrainableNetLayer l2 = RopeGroupedQueryAttentionLayer.of(9, 2, 1, 8, causal);
    NetLayers.initialize(l1, new Random(42));
    NetLayers.initialize(l2, new Random(42));
    Tensor x = RandomVariate.of(NormalDistribution.standard(), 20, 11, 9);
    Tensor y1 = l1.forwardBatch(x);
    Tensor y2 = l2.forwardBatch(x);
    Tolerance.CHOP.requireClose(y1, y2);
    Tensor b1 = l1.backBatch(y1);
    Tensor b2 = l2.backBatch(y2);
    Tolerance.CHOP.requireClose(b1, b2);
    DeterminateTensorQ.require(b1);
    DeterminateTensorQ.require(b2);
  }

  @ParameterizedTest
  @ValueSource(booleans = { false, true })
  void testAsisInSyncBatch(boolean causal) {
    TrainableNetLayer l1 = GroupedQueryAttentionLayer.of(9, 2, 1, 8, causal, false);
    TrainableNetLayer l2 = DeprGroupedQueryAttentionLayer.of(9, 2, 1, 8, causal);
    NetLayers.initialize(l1, new Random(42));
    NetLayers.initialize(l2, new Random(42));
    Tensor x = RandomVariate.of(NormalDistribution.standard(), 20, 11, 9);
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
