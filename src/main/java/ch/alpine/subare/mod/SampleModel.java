// code by jph
package ch.alpine.subare.mod;

import ch.alpine.tensor.Tensor;

/** name of class is motivated by box on p.169 */
public interface SampleModel {
  /** the reward function is not necessarily deterministic
   * 
   * @param state
   * @param action
   * @param next
   * @return reward may vary even for invariant input */
  // Scalar reward(Tensor state, Tensor action, Tensor next);
  SaSample saSample(Tensor state, Tensor action);
}
