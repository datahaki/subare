// code by jph
package ch.alpine.subare.util;

import ch.alpine.tensor.Tensor;

public interface MoveModel {
  /** the move function is not necessarily deterministic, i.e.
   * two consecutive calls may return different values
   * 
   * @param state
   * @param action
   * @return new state as consequence of given state and action */
  Tensor move(Tensor state, Tensor action);
}
