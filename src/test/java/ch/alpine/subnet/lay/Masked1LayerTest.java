// code by jph
package ch.alpine.subnet.lay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.lay.red.Extract1Layer;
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

class Masked1LayerTest {
  @Test
  void testExtract() {
    Tensor x = Tensors.fromString("{{3,0},{0,1},{9,0}}");
    NetLayer netLayer = NetChain.join(new Extract1Layer(0));
    Masked1Layer maskedLayer = new Masked1Layer(netLayer, SquaredErrorLoss.INSTANCE);
    Serialization.copy(maskedLayer);
    Tensor y = maskedLayer.forward(x);
    IO.println(y);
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
    Tensor X = Tensors.fromString("{{{3,0},{0,1},{9,0}},{{3,0},{0,1},{9,0}}}");
    Tensor Y = maskedLayer.forwardBatch(X);
    lossFunction.computeBatch(Y, Y);
    assertEquals(Dimensions.of(Y), List.of(2, 3));
    Tensor B = maskedLayer.backBatch(Y);
    assertEquals(Dimensions.of(B), Dimensions.of(X));
  }
}
