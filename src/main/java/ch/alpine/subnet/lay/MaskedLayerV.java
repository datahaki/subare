// code by jph
package ch.alpine.subnet.lay;

import java.io.Serializable;
import java.util.Objects;
import java.util.stream.Stream;

import ch.alpine.subnet.los.LossFunction;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.ext.Integers;

public class MaskedLayerV implements SpecialTerminalLayer, Serializable {
  private final NetLayer netLayer;
  private transient Tensor inputCache;

  /** @param netLayer that takes input tensor of 2xN and outputs N */
  public MaskedLayerV(NetLayer netLayer) {
    this.netLayer = Objects.requireNonNull(netLayer);
  }

  private Tensor inject(Tensor x, Tensor y) {
    y = y.copy();
    Tensor valu = x.ref(0);
    Tensor mask = x.ref(1);
    Integers.requireEquals(mask.length(), y.length());
    for (int i = 0; i < mask.length(); ++i)
      if (Scalars.isZero(mask.Get(i)))
        y.set(valu.ref(i), i);
    return y;
  }

  @Override
  public Tensor forward(Tensor x) {
    Tensor y = netLayer.forward(inputCache = x);
    return inject(x, y);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    Tensor Y = netLayer.forwardBatch(inputCache = X);
    return TensorZip.of(this::inject, X, Y);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    // TODO explicit apply zero to unmasked places
    Tensor back = netLayer.back(gradOutput);
    back.set(Scalar::zero, 1, Tensor.ALL);
    return back;
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    Tensor backBatch = netLayer.backBatch(gradOutput);
    backBatch.set(Scalar::zero, Tensor.ALL, 1, Tensor.ALL);
    return backBatch;
  }
  // @Override
  // public Tensor back(Tensor gradOutput) {
  // Tensor maskedGrad = Times.of(inputCache.ref(1), gradOutput);
  // Tensor back = netLayer.back(maskedGrad);
  // back.set(Scalar::zero, 1, Tensor.ALL);
  // return back;
  // }
  //
  // @Override
  // public Tensor backBatch(Tensor gradOutput) {
  // Tensor maskedGrad = TensorZip.of(Times::of, inputCache.get(Tensor.ALL, 1), gradOutput);
  // Tensor backBatch = netLayer.backBatch(maskedGrad);
  // backBatch.set(Scalar::zero, Tensor.ALL, 1, Tensor.ALL);
  // return backBatch;
  // }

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
    // TODO generalize to allow for other loss functions
    return new MaskedLossFunctionV(SquaredErrorLoss.INSTANCE) {
      @Override
      protected Tensor inputCache() {
        return inputCache;
      }
    };
  }
}
