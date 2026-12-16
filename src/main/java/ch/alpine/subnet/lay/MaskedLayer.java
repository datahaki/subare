// code by jph
package ch.alpine.subnet.lay;

import java.io.Serializable;
import java.util.Objects;
import java.util.stream.Stream;

import ch.alpine.subnet.los.LossFunction;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.VectorQ;
import ch.alpine.tensor.ext.Integers;

/** Residual layers help solve a problem called the vanishing gradient problem
 * and make it easier to train very deep neural networks.
 * 
 * Their main benefits are:
 * Better gradient flow: Gradients can travel through shortcut connections.
 * Easier training: Deep networks become easier to optimize.
 * Preserving information: The original input is not lost as it passes through layers.
 * Deeper networks: They allow neural networks to have many more layers. */
public class MaskedLayer implements SpecialTerminalLayer, Serializable {
  private final NetLayer netLayer;
  private transient Tensor inputCache;

  /** @param netLayer that takes input tensor of 2xN and outputs N */
  public MaskedLayer(NetLayer netLayer) {
    this.netLayer = Objects.requireNonNull(netLayer);
  }

  Tensor fix(Tensor x, Tensor y) {
    y = y.copy();
    Tensor valu = x.ref(0);
    Tensor mask = x.ref(1);
    Integers.requireEquals(mask.length(), y.length());
    for (int i = 0; i < mask.length(); ++i) {
      if (Scalars.isZero(mask.Get(i)))
        y.set(valu.ref(i), i);
    }
    VectorQ.requireLength(y, mask.length());
    return y;
  }

  @Override
  public Tensor forward(Tensor x) {
    Tensor y = netLayer.forward(inputCache = x);
    return fix(x, y);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    Tensor Y = netLayer.forwardBatch(inputCache = X);
    return TensorZip.of(this::fix, X, Y);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    Tensor back = netLayer.back(gradOutput);
    back.set(Array.numericZeros(Dimensions.of(inputCache)), 1);
    return back;
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    Tensor backBatch = netLayer.backBatch(gradOutput);
    IO.println(Dimensions.of(backBatch));
    backBatch.set(Array.numericZeros(Dimensions.of(inputCache)), Tensor.ALL, 1);
    return backBatch;
  }

  @Override
  public Stream<NetLayer> nested() {
    return Stream.of(netLayer);
  }

  @Override
  public String toString() {
    return "MaskedLayer";
  }

  @Override
  public LossFunction lossFunction() {
    return new MaskedLossFunction(SquaredErrorLoss.INSTANCE) {
      @Override
      protected Tensor inputCache() {
        return inputCache;
      }
    };
  }
}
