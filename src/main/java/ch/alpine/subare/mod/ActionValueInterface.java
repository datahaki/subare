// code by jph
package ch.alpine.subare.mod;

import java.util.List;

import ch.alpine.tensor.Tensor;

@FunctionalInterface
public interface ActionValueInterface {
  /** @param state
   * @param action
   * @return non-empty list of all possible SaResult s. probabilities sum up to 1 */
  List<SaResult> saResult(Tensor state, Tensor action);
}
