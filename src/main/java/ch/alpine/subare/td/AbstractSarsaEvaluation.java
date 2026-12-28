// code by jph, fluric
package ch.alpine.subare.td;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.PolicyExt;
import ch.alpine.subare.util.StateAction;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

class AbstractSarsaEvaluation implements SarsaEvaluation {
  @Override
  public final Scalar evaluate(Tensor state, PolicyExt policy) {
    DiscreteModel discreteModel = policy.discreteModel();
    return discreteModel.actions(state).stream() //
        .anyMatch(action -> policy.sac().isEncountered(StateAction.key(state, action))) //
            ? crossEvaluate(state, policy, policy)
            : RealScalar.ZERO; // case if empty, i.e. state is terminal, ideally DO NOT CALL !
  }

  @Override
  public Scalar crossEvaluate(Tensor state, PolicyExt policy1, PolicyExt policy2) {
    Tensor action = policy1.sample(state);
    return policy2.qsaInterface().value(state, action);
  }
}
