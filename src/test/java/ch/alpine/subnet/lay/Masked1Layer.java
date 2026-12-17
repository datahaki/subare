// code by jph
package ch.alpine.subnet.lay;

import java.io.Serializable;
import java.util.stream.Stream;

import ch.alpine.subnet.los.LossFunction;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.red.Times;

public class Masked1Layer implements SpecialTerminalLayer, Serializable {
  private static final int VALUE_COL = 0;
  private static final int MASK_COL = 1;
  private final NetLayer netLayer;
  private final LossFunction baseLossFunction;
  private transient Tensor inputCache;

  /** @param netLayer that takes input tensor of {n, 2} and outputs {n} */
  public Masked1Layer(NetLayer netLayer, LossFunction baseLossFunction) {
    this.netLayer = netLayer;
    this.baseLossFunction = baseLossFunction;
  }

  public Masked1Layer(NetLayer netLayer) {
    this(netLayer, SquaredErrorLoss.INSTANCE);
  }

  private Tensor inject(Tensor x, Tensor y) {
    Tensor mask = x.get(Tensor.ALL, MASK_COL);
    Integers.requireEquals(mask.length(), y.length());
    Tensor out = y;
    for (int i = 0; i < mask.length(); ++i)
      if (Scalars.isZero(mask.Get(i))) {
        if (out == y)
          out = y.copy();
        out.set(x.Get(i, VALUE_COL), i);
      }
    return out;
  }

  private static Tensor zeroMaskGrad(Tensor gradInput, boolean batch) {
    if (batch)
      gradInput.set(Scalar::zero, Tensor.ALL, Tensor.ALL, MASK_COL);
    else
      gradInput.set(Scalar::zero, Tensor.ALL, MASK_COL);
    return gradInput;
  }

  @Override
  public Tensor forward(Tensor x) {
    return inject(x, netLayer.forward(inputCache = x));
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return TensorZip.of(this::inject, X, netLayer.forwardBatch(inputCache = X));
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    Tensor mask = inputCache.get(Tensor.ALL, MASK_COL);
    return zeroMaskGrad(netLayer.back(Times.of(mask, gradOutput)), false);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    Tensor masks = inputCache.get(Tensor.ALL, Tensor.ALL, MASK_COL);
    return zeroMaskGrad(netLayer.backBatch(Times.of(masks, gradOutput)), true);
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
    return new Masked1LossFunction(baseLossFunction) {
      @Override
      protected Tensor inputCache() {
        return inputCache;
      }
    };
  }
}
