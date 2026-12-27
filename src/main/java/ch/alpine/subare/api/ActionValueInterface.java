// code by jph
package ch.alpine.subare.api;

import java.util.List;

import ch.alpine.tensor.Tensor;

@FunctionalInterface
public interface ActionValueInterface {
  /** @param state
   * @param action
   * @return non-empty list of all possible SaResult s. probabilities sum up to 1 */
  List<SaResult> saResults(Tensor state, Tensor action);
}
