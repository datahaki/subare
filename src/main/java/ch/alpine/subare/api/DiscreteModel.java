// code by jph
package ch.alpine.subare.api;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

public interface DiscreteModel {
  /** @return all unique states, or null if states are too numerous */
  Tensor allStates();

  /** @return states that are candidates to start an episode, or null if states are too numerous
   * @throws Exception */
  Tensor startStates();

  /** @param state
   * @return all actions possible to execute from given state
   * @implSpec repeated calls return equal results */
  Tensor actions(Tensor state);

  /** @param state
   * @param action
   * @return one specific result of the transition from state by action */
  StepRecord sample(Tensor state, Tensor action);

  /** the discount factor can be negative for minimax turn based games
   * as in tic tac toe
   * 
   * @return discount factor in the interval [-1, 1] */
  Scalar gamma();
}
