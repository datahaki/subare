// code by jph
package ch.alpine.subare.api;

import ch.alpine.tensor.Tensor;

/** {@link FullDiscreteModel} and {@link ActionValueInterface} */
public interface StandardModel extends DiscreteModel {
  // TODO states() is not suitable for ...
  /** @return all states, elements are unique */
  Tensor states();
}
