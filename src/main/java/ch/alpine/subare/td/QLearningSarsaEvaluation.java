// code by jph, fluric
package ch.alpine.subare.td;

import java.util.List;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.math.RobustArgMax;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.util.StateAction;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.red.Max;

class QLearningSarsaEvaluation implements SarsaEvaluation {
  @Override // from SarsaEvaluation
  public Scalar evaluate(Tensor state, Policy policy) {
    DiscreteModel discreteModel = policy.discreteModel();
    PolicyBase policyBase = (PolicyBase) policy;
    return discreteModel.actions(state).stream() //
        .filter(action -> policyBase.sac().isEncountered(StateAction.key(state, action))) //
        .map(action -> policyBase.qsaInterface().value(state, action)) //
        .reduce(Max::of) //
        .orElse(RealScalar.ZERO); // ideally DO NOT CALL if terminal!!!
  }

  @Override // from SarsaEvaluation
  public Scalar crossEvaluate(Tensor state, Policy policy1, Policy policy2) {
    DiscreteModel discreteModel = policy1.discreteModel();
    PolicyBase p1 = (PolicyBase) policy1;
    PolicyBase p2 = (PolicyBase) policy2;
    Scalar value = RealScalar.ZERO;
    Tensor actions = Tensor.of(discreteModel.actions(state).stream() //
        .filter(action -> p1.sac().isEncountered(StateAction.key(state, action))));
    if (Tensors.isEmpty(actions))
      return RealScalar.ZERO;
    Tensor eval = Tensor.of(actions.stream().map(action -> p1.qsaInterface().value(state, action)));
    List<Integer> list = RobustArgMax.DEFAULT.list(eval);
    Scalar weight = Rational.of(1, list.size()); // uniform distribution among best actions
    for (int index : list) {
      Tensor action = actions.get(index);
      value = value.add(p2.qsaInterface().value(state, action).multiply(weight)); // use Qsa2 to evaluate state-action pair
    }
    return value;
  }
}
