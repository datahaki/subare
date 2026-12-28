// code by jph
package ch.alpine.subare.pol;

import java.util.Set;
import java.util.stream.Collectors;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.util.StateAction;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.num.Boole;
import ch.alpine.tensor.pdf.RandomChoice;

public class FixedRandomPolicy implements Policy {
  private final DiscreteModel discreteModel;
  private final Set<Tensor> set;

  public FixedRandomPolicy(DiscreteModel discreteModel) {
    this.discreteModel = discreteModel;
    set = discreteModel.allStates().stream() //
        .map(state -> StateAction.key(state, RandomChoice.of(discreteModel.actions(state)))) //
        .collect(Collectors.toSet());
  }

  @Override
  public DiscreteModel discreteModel() {
    return discreteModel;
  }

  @Override // from Policy
  public final Scalar probability(Tensor state, Tensor action) {
    return Boole.of(set.contains(StateAction.key(state, action)));
  }

  @Override
  public Tensor pdf(Tensor state) {
    return TensorMap.of(action -> probability(state, action), discreteModel.actions(state));
  }
}
