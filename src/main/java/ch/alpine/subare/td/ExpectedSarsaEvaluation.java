// code by jph, fluric
package ch.alpine.subare.td;

import java.util.stream.IntStream;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.util.StateAction;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Throw;

class ExpectedSarsaEvaluation extends AbstractSarsaEvaluation {
  @Override
  public Scalar crossEvaluate(Tensor state, Policy policy1, Policy policy2) {
    PolicyBase _pb1 = (PolicyBase) policy1;
    PolicyBase _pb2 = (PolicyBase) policy2;
    Throw.unless(policy1.discreteModel() == policy2.discreteModel());
    DiscreteModel discreteModel = policy1.discreteModel();
    final Tensor actions = discreteModel.actions(state);
    int[] array = IntStream.range(0, actions.length()) //
        .filter(i -> _pb1.sac().isEncountered(StateAction.key(state, actions.ref(i)))).toArray();
    if (array.length == 0)
      return RealScalar.ZERO;
    Tensor pdf = policy1.pdf(state);
    Tensor values = Tensor.of(actions.stream() //
        .map(action -> _pb2.qsaInterface().value(state, action))); //
    // FIXME what is the formula !?
    if (pdf.length() != values.length()) {
      IO.println("mismatch:");
      IO.println("state=" + state);
      IO.println("actions=" + actions);
      IO.println("policy1.pdf=" + pdf);
      IO.println("policy2.val=" + values);
    }
    return (Scalar) pdf.dot(values);
  }
}
