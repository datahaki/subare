// code by gemini
package ch.alpine.subnet.lay;

import java.io.Serializable;

import ch.alpine.subnet.los.LossFunction;
import ch.alpine.subnet.los.NetLoss;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.red.Mean;
import ch.alpine.tensor.red.Times;
import ch.alpine.tensor.sca.InvertUnlessZero;

public abstract class Masked1LossFunction implements LossFunction, Serializable {
  private static final int MASK_COL = 1;
  private final LossFunction lossFunction;

  public Masked1LossFunction(LossFunction lossFunction) {
    this.lossFunction = lossFunction;
  }

  private Tensor maskScale(Tensor masks) {
    return TensorMap.of(Mean::ofVector, masks).maps(InvertUnlessZero.FUNCTION);
  }

  @Override
  public final NetLoss compute(Tensor prediction, Tensor target) {
    NetLoss netLoss = lossFunction.compute(prediction, target);
    Scalar factor = (Scalar) maskScale(Tensors.of(inputCache().get(Tensor.ALL, MASK_COL))).Get(0);
    return new NetLoss(netLoss.loss().multiply(factor), Times.of(factor, netLoss.gradOutput()));
  }

  @Override
  public final NetLoss computeBatch(Tensor prediction, Tensor target) {
    NetLoss netLoss = lossFunction.computeBatch(prediction, target);
    Tensor factor = maskScale(inputCache().get(Tensor.ALL, Tensor.ALL, MASK_COL));
    // Tensor loss = netLoss.loss() instanceof Scalar
    // ? netLoss.loss().multiply(Mean.of(factor))
    // : Mean.of(Times.of(factor, netLoss.loss()));
    // return new NetLoss(loss, Times.of(factor, netLoss.gradOutput()));
    return null; // FIXME
  }

  protected abstract Tensor inputCache();

  @Override
  public String toString() {
    return MathematicaFormat.concise("Masked", lossFunction);
  }
}
