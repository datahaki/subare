// code by jph
package ch.alpine.subnet.lay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.lay.lin.LinearLayer;
import ch.alpine.subnet.lay.red.Extract0Layer;
import ch.alpine.subnet.lay.str.Flatten1Layer;
import ch.alpine.subnet.los.LossFunction;
import ch.alpine.subnet.los.NetLoss;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.VectorQ;
import ch.alpine.tensor.ext.Serialization;

class MaskedLayerVTest {
  @Test
  void testLinear() {
    Tensor x = Tensors.fromString("{{3,0,9},{0,1,0}}");
    LinearLayer linearLayer = new LinearLayer(6, 3);
    NetLayers.initialize(linearLayer);
    NetLayer netLayer = NetChain.join(new Flatten1Layer(), linearLayer);
    MaskedLayerV maskedLayer = new MaskedLayerV(netLayer, SquaredErrorLoss.INSTANCE);
    Serialization.copy(maskedLayer);
    Tensor y = maskedLayer.forward(x);
    VectorQ.requireLength(y, 3);
    Tensor back = maskedLayer.back(y);
    assertEquals(Dimensions.of(back), Dimensions.of(x));
    // IO.println("back=" + Dimensions.of(back));
    // IO.println(back);
    Tensor X = Tensors.fromString("{{{3,0,0},{0,1,1}},{{7,8,9},{1,0,0}}}");
    Tensor Y = maskedLayer.forwardBatch(X);
    linearLayer.backBatch(Y);
    assertEquals(Dimensions.of(Y), List.of(2, 3));
    Tensor B = maskedLayer.backBatch(Y);
    assertEquals(Dimensions.of(B), Dimensions.of(X));
  }

  @Test
  void testExtract() {
    Tensor x = Tensors.fromString("{{3,0,9},{0,1,0}}");
    NetLayer netLayer = NetChain.join(new Extract0Layer(0));
    MaskedLayerV maskedLayer = new MaskedLayerV(netLayer, SquaredErrorLoss.INSTANCE);
    Serialization.copy(maskedLayer);
    Tensor y = maskedLayer.forward(x);
    LossFunction lossFunction = maskedLayer.lossFunction();
    Tensor p = Tensors.fromString("{3,4,9}");
    NetLoss netLoss = lossFunction.compute(y, p);
    Scalar loss = netLoss.loss();
    assertEquals(loss, RealScalar.of(4 * 4 * 3));
    Tensor gradOutput = netLoss.gradOutput();
    assertEquals(gradOutput, Tensors.vector(0, -24, 0));
    VectorQ.requireLength(y, 3);
    Tensor back = maskedLayer.back(y);
    assertEquals(Dimensions.of(back), Dimensions.of(x));
    // IO.println("back=" + Dimensions.of(back));
    // IO.println(back);
    Tensor X = Tensors.fromString("{{{3,0,0},{0,1,1}},{{7,8,9},{1,0,0}}}");
    Tensor Y = maskedLayer.forwardBatch(X);
    lossFunction.computeBatch(Y, Y);
    assertEquals(Dimensions.of(Y), List.of(2, 3));
    Tensor B = maskedLayer.backBatch(Y);
    assertEquals(Dimensions.of(B), Dimensions.of(X));
  }
}
