// code by jph
package ch.alpine.subare.mod;

import ch.alpine.tensor.Tensor;

/** name of class is motivated by box on p.169 */
@FunctionalInterface
public interface SampleModel {
  /** @param state
   * @param action
   * @return */
  SaSample saSample(Tensor state, Tensor action);
}
