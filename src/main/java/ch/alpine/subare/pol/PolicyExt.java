// code by jph
package ch.alpine.subare.pol;

import ch.alpine.tensor.Tensor;

public interface PolicyExt extends Policy, QsaInterfaceSupplier, StateActionCounterSupplier {
  /** @param state
   * @return vector of actions that are equally optimal */
  // TODO there is no such concept of "several best", there is simply the PDF
  // ... several best only is a concept of to Q(SA)
  @Deprecated
  Tensor getBestActions(Tensor state);

  PolicyExt copy();
}
