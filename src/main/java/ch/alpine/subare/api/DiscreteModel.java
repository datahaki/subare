// code by jph
package ch.alpine.subare.api;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

public interface DiscreteModel {
  /** @param state
   * @return all actions possible to execute from given state */
  Tensor actions(Tensor state);

  /** @return discount factor in the interval [0, 1] */
  Scalar gamma();

  /** @param state
   * @param action
   * @return one specific result of the transition from state by action */
  StepRecord sample(Tensor state, Tensor action);
}
