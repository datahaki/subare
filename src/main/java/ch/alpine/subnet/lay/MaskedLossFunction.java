package ch.alpine.subnet.lay;

import java.io.Serializable;

import ch.alpine.subnet.los.LossFunction;
import ch.alpine.subnet.los.NetLoss;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.red.Mean;
import ch.alpine.tensor.red.Times;
import ch.alpine.tensor.sca.InvertUnlessZero;

public abstract class MaskedLossFunction implements LossFunction, Serializable {
  private final LossFunction lossFunction;

  public MaskedLossFunction(LossFunction lossFunction) {
    this.lossFunction = lossFunction;
  }

  @Override
  public final NetLoss compute(Tensor prediction, Tensor target) {
    NetLoss netLoss = lossFunction.compute(prediction, target);
    Tensor inputCache = inputCache();
    Scalar factor = InvertUnlessZero.FUNCTION.apply(Mean.ofVector(inputCache.ref(1)));
    return new NetLoss( //
        netLoss.loss().multiply(factor), //
        Times.of(factor, netLoss.gradOutput()));
  }

  @Override
  public final NetLoss computeBatch(Tensor prediction, Tensor target) {
    NetLoss netLoss = lossFunction.computeBatch(prediction, target);
    Tensor inputCache = inputCache();
    Tensor factor = TensorMap.of(Mean::ofVector, inputCache.get(Tensor.ALL, 1)) //
        .maps(InvertUnlessZero.FUNCTION);
    return new NetLoss( //
        netLoss.loss(), //
        Times.of(factor, netLoss.gradOutput()));
  }

  protected abstract Tensor inputCache();

  @Override
  public String toString() {
    return "Masked" + SquaredErrorLoss.INSTANCE.toString();
  }
}
