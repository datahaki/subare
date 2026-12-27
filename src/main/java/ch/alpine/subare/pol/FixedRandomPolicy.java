// code by jph
package ch.alpine.subare.pol;

import java.util.Set;
import java.util.stream.Collectors;

import ch.alpine.subare.mod.FullDiscreteModel;
import ch.alpine.subare.util.StateAction;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.num.Boole;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomChoice;
import ch.alpine.tensor.pdf.d.CategoricalDistribution;

public class FixedRandomPolicy implements Policy {
  private final FullDiscreteModel discreteModel;
  private final Set<Tensor> set;

  public FixedRandomPolicy(FullDiscreteModel discreteModel) {
    this.discreteModel = discreteModel;
    set = discreteModel.states().stream() //
        .map(state -> StateAction.key(state, RandomChoice.of(discreteModel.actions(state)))) //
        .collect(Collectors.toSet());
  }

  @Override // from Policy
  public final Scalar probability(Tensor state, Tensor action) {
    return Boole.of(set.contains(StateAction.key(state, action)));
  }

  @Override // from Policy
  public Distribution getDistribution(Tensor state) {
    Tensor pdf = TensorMap.of(action -> probability(state, action), discreteModel.actions(state));
    return CategoricalDistribution.fromUnscaledPDF(pdf);
  }
}
