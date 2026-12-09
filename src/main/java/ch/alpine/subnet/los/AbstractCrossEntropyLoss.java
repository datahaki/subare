// code by jph
package ch.alpine.subnet.los;

import java.io.Serializable;

import ch.alpine.subnet.lay.red.ArgMaxLayer;
import ch.alpine.tensor.Tensor;

public abstract class AbstractCrossEntropyLoss implements LossFunction, Serializable {
  final CrossEntropyLoss crossEntropyLoss;

  protected AbstractCrossEntropyLoss(CrossEntropyLoss crossEntropyLoss) {
    this.crossEntropyLoss = crossEntropyLoss;
  }

  /** @param _p is discarded, probabilities() will be queried instead
   * @param target is a scalar of integer value between 0, 1, 2, and "number of classes"
   * @return */
  @Override
  public NetLoss compute(Tensor _p, Tensor target) {
    return crossEntropyLoss.compute(probabilities(), target);
  }

  /** @param _p is discarded, probabilities() will be queried instead
   * @param target vector of integers
   * @return */
  @Override
  public NetLoss computeBatch(Tensor _p, Tensor target) {
    return crossEntropyLoss.computeBatch(probabilities(), target);
  }

  /** @return probabilities = SoftmaxVector.of(logits) provided by {@link ArgMaxLayer} */
  protected abstract Tensor probabilities();

  @Override
  public String toString() {
    return crossEntropyLoss.toString();
  }
}
