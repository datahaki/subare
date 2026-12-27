// code by jph
package ch.alpine.subare.mod;

import java.util.List;

import ch.alpine.tensor.Tensor;

public interface ActionValueInterface {
  List<SaResult> saResult(Tensor state, Tensor action);

  /** @param state
   * @param action
   * @return all states that are a possible result of taking action in given state */
  Tensor transitions(Tensor state, Tensor action);
}
