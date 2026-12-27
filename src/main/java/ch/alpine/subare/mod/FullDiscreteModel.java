// code by jph
package ch.alpine.subare.mod;

import ch.alpine.tensor.Tensor;

public interface FullDiscreteModel extends DiscreteModel {
  // TODO states() is not suitable for ...
  /** @return all states, elements are unique */
  Tensor states();
}
