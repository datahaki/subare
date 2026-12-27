// code by jph
package ch.alpine.subare.api;

import ch.alpine.tensor.Tensor;

public interface MonteCarloInterface extends StandardModel {
  /** @return states that are candidates to start an episode */
  Tensor startStates();
}
