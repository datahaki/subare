// code by jph
package ch.alpine.subare.util;

import java.util.Collections;
import java.util.List;
import java.util.stream.Collectors;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.math.Index;
import ch.alpine.tensor.Tensor;

/** only suitable for models with all states as start states */
class TabularStepBatch {
  private final DiscreteModel discreteModel;
  private final List<Tensor> list;
  private int index = 0;

  /** constructor generates randomized batch of steps
   * collection consists of all state-action pairs including terminal states */
  public TabularStepBatch(DiscreteModel discreteModel) {
    this.discreteModel = discreteModel;
    Index index = DiscreteUtils.build(discreteModel, discreteModel.allStates());
    list = index.keys().stream().collect(Collectors.toList());
    Collections.shuffle(list);
  }

  public boolean hasNext() {
    return index < list.size();
  }

  public StepRecord next() {
    Tensor key = list.get(index);
    ++index;
    return step(key.get(0), key.get(1));
  }

  private StepRecord step(Tensor state, Tensor action) {
    return discreteModel.sample(state, action);
  }
}
