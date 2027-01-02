// code by jph, fluric
package ch.alpine.subare.td;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.Policies;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.util.StateAction;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

class OriginalSarsaEvaluation extends AbstractSarsaEvaluation {
  @Override
  public Scalar crossEvaluate(Tensor state, Policy policy1, Policy policy2) {
    PolicyBase p1 = (PolicyBase) policy1;
    PolicyBase p2 = (PolicyBase) policy2;
    DiscreteModel discreteModel = policy1.discreteModel();
    Tensor actions = Tensor.of(discreteModel.actions(state).stream() //
        .filter(action -> p1.sac().isEncountered(StateAction.key(state, action))));
    if (Tensors.isEmpty(actions))
      return RealScalar.ZERO;
    Tensor action = Policies.sample(policy1, state);
    return p2.qsaInterface().value(state, action);
  }
}
