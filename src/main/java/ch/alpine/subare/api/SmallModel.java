// code by jph
package ch.alpine.subare.api;

import ch.alpine.tensor.Tensor;

public interface SmallModel extends DiscreteModel {
  /** @return all states, elements are unique */
  Tensor states();
}
