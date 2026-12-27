// code by jph
package ch.alpine.subare.mod;

import ch.alpine.tensor.Tensor;

public interface MonteCarloInterface extends TabularModel {
  /** @return states that are candidates to start an episode */
  Tensor startStates();

  /** Remark:
   * the list of possible actions from a terminal state should have length == 1
   * 
   * @param state
   * @return true if state is terminal state, in which case the episode ends */
  boolean isTerminal(Tensor state);
}
