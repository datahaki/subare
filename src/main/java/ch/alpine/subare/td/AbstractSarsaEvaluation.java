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

class AbstractSarsaEvaluation implements SarsaEvaluation {
  @Override
  public final Scalar evaluate(Tensor state, Policy policy) {
    DiscreteModel discreteModel = policy.discreteModel();
    PolicyBase policyBase = (PolicyBase) policy;
    return discreteModel.actions(state).stream() //
        .anyMatch(action -> policyBase.sac().isEncountered(StateAction.key(state, action))) //
            ? crossEvaluate(state, policy, policy)
            : RealScalar.ZERO; // case if empty, i.e. state is terminal, ideally DO NOT CALL !
  }

  @Override
  public Scalar crossEvaluate(Tensor state, Policy policy1, Policy policy2) {
    Tensor action = Policies.sample(policy1, state);
    PolicyBase policyBase = (PolicyBase) policy2;
    return policyBase.qsaInterface().value(state, action);
  }
}
