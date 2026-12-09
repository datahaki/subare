// code by jph
package ch.alpine.subnet.los;

import java.io.Serializable;

import ch.alpine.subnet.lay.red.ArgMaxLayer;
import ch.alpine.tensor.Tensor;

public abstract class ModifiedPredictionLoss implements LossFunction, Serializable {
  private final LossFunction lossFunction;

  protected ModifiedPredictionLoss(LossFunction lossFunction) {
    this.lossFunction = lossFunction;
  }

  /** @param _p is discarded, probabilities() will be queried instead
   * @param target is a scalar of integer value between 0, 1, 2, and "number of classes"
   * @return */
  @Override
  public final NetLoss compute(Tensor _p, Tensor target) {
    return lossFunction.compute(prediction(), target);
  }

  /** @param _p is discarded, probabilities() will be queried instead
   * @param target vector of integers
   * @return */
  @Override
  public final NetLoss computeBatch(Tensor _p, Tensor target) {
    return lossFunction.computeBatch(prediction(), target);
  }

  /** @return for instance
   * probabilities = SoftmaxVector.of(logits) provided by {@link ArgMaxLayer} */
  protected abstract Tensor prediction();

  @Override
  public final String toString() {
    return lossFunction.toString();
  }
}
