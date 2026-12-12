// code by jph
package ch.alpine.subnet.lay.att;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import ch.alpine.subnet.lay.NetLayers;
import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.subnet.lay.att.DeprSelfAttentionLayer.StepCache;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.opt.NetOptimizers;
import ch.alpine.subnet.run.NetTrain;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.chq.DeterminateTensorQ;
import ch.alpine.tensor.mat.IdentityMatrix;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.Chop;

class SelfAttentionLayerTest {
  @ParameterizedTest
  @ValueSource(booleans = { false, true })
  void testInSync(boolean causal) {
    TrainableNetLayer l1 = CutSelfAttentionLayer.of(7, 20, causal, false);
    TrainableNetLayer l2 = DeprSelfAttentionLayer.of(7, 20, causal);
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

  @ParameterizedTest
  @ValueSource(booleans = { false, true })
  void testInSyncBatch(boolean causal) {
    TrainableNetLayer l1 = CutSelfAttentionLayer.of(7, 20, causal, false);
    TrainableNetLayer l2 = DeprSelfAttentionLayer.of(7, 20, causal);
    NetLayers.initialize(l1, new Random(42));
    NetLayers.initialize(l2, new Random(42));
    Tensor x = RandomVariate.of(NormalDistribution.standard(), 20, 9, 7);
    Tensor y1 = l1.forwardBatch(x);
    Tensor y2 = l2.forwardBatch(x);
    Tolerance.CHOP.requireClose(y1, y2);
    Tensor b1 = l1.backBatch(y1);
    Tensor b2 = l2.backBatch(y2);
    Tolerance.CHOP.requireClose(b1, b2);
    DeterminateTensorQ.require(b1);
    DeterminateTensorQ.require(b2);
  }

  @Test
  void test() {
    Random random = new Random(42);
    DeprSelfAttentionLayer selfAttentionLayer = new DeprSelfAttentionLayer(2, 2, false);
    NetLayers.initialize(selfAttentionLayer, random);
    final Tensor x = Tensors.fromString("{{1,0},{0,1},{1,1}}");
    final Tensor y = Tensors.fromString("{{0,1},{1,0},{1,1}}");
    TrainingData trainingData = new TrainingData(Tensors.of(x), Tensors.of(y));
    NetModel netModel = new NetModel(selfAttentionLayer, SquaredErrorLoss.INSTANCE);
    NetTrain netTrain = new NetTrain(netModel, NetOptimizers.ADAM_W.with(0.01, 0.9, 0.99));
    netTrain.setMaxEpochs(10000);
    netTrain.runAsBatches(trainingData, 1);
    {
      StepCache stepCache = selfAttentionLayer.attendSingle(x);
      Chop._02.requireClose(stepCache.pv(), y);
      Tensor attentionWeights = stepCache.p();
      Chop._03.requireClose(attentionWeights, IdentityMatrix.of(3));
    }
    {
      Tensor t = Tensors.fromString("{{1,0},{0,1},{0,0}}");
      StepCache stepCache = selfAttentionLayer.attendSingle(t);
      Tensor e = Tensors.fromString("{{0,1},{1,0},{1/3,1/3}}");
      Chop._02.requireClose(stepCache.pv(), e);
      Tensor attentionWeights = stepCache.p();
      Tensor aw = Tensors.fromString("{{1,0,0},{0,1,0},{1/3,1/3,1/3}}");
      Chop._03.requireClose(aw, attentionWeights);
    }
    {
      Tensor t = Tensors.fromString("{{1,0},{0,1},{0.001,0}}");
      StepCache stepCache = selfAttentionLayer.attendSingle(t);
      Tensor e = Tensors.fromString("{{0,1}, {1,0}, {0.3272852713125344, 0.3408699389467586}}");
      Chop._02.requireClose(stepCache.pv(), e);
      // Tensor attentionWeights = stepCache.p();
      // IO.println(MatrixForm.of(attentionWeights.maps(Round._4)));
      // Tensor aw = Tensors.fromString("{{1,0,0},{0,1,0},{1/3,1/3,1/3}}");
      // Chop._03.requireClose(aw, attentionWeights);
    }
  }

  @Test
  void testDims() {
    DeprSelfAttentionLayer selfAttentionLayer = new DeprSelfAttentionLayer(8, 10, false);
    NetLayers.initialize(selfAttentionLayer);
    Tensor x = RandomVariate.of(NormalDistribution.standard(), 20, 8);
    Tensor y = selfAttentionLayer.forward(x);
    assertEquals(Dimensions.of(y), List.of(20, 10));
  }
}
