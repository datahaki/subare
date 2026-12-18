// code by jph
package ch.alpine.subnet.lay.lin;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.NetLayers;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.subnet.opt.NetOptimizers;
import ch.alpine.subnet.run.NetTrain;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.chq.DeterminateTensorQ;
import ch.alpine.tensor.jet.Jet;
import ch.alpine.tensor.mat.DiagonalMatrix;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;

class LinearLayerTest {
  @Test
  void testInitialize() {
    NetLayer ll = new LinearLayer(2, 3);
    NetLayers.initialize(ll);
    Tensor y = ll.forward(Tensors.vector(10, 10));
    DeterminateTensorQ.require(y);
  }

  @Test
  void test() {
    LinearLayer linearLayer = new LinearLayer(1, 1);
    linearLayer.W = DiagonalMatrix.full(Tensors.vector(3));
    linearLayer.b = Tensors.vector(5);
    Jet js = Jet.identity(RealScalar.of(4), 2);
    Tensor x = Tensors.of(js);
    Tensor y = linearLayer.forward(x);
    Tensor d = linearLayer.back(y);
    assertEquals(d.Get(0), Jet.of(Tensors.vector(51, 9)));
  }

  @ParameterizedTest
  @ValueSource(ints = { 5, 10, 20 })
  void testTrainingBatch(int d_out) {
    Integer d_in = 3;
    Integer samples = 30;
    Scalar learningRate = RealScalar.of(0.02);
    Distribution distribution = NormalDistribution.standard();
    NetLayer netLayer = NetChain.join(new LinearLayer(d_in, d_out));
    NetLayers.initialize(netLayer);
    Tensor xdata = RandomVariate.of(distribution, samples, d_in);
    Tensor ydata = netLayer.forwardBatch(xdata);
    TrainingData trainingData = new TrainingData(xdata, ydata);
    // ---
    NetLayers.initialize(netLayer);
    NetTrain netTrain = new NetTrain(NetModels.sqError(netLayer), NetOptimizers.SIMPLE.with(learningRate));
    netTrain.setMaxEpochs(3);
    netTrain.runAsBatches(trainingData, 2);
  }
}
