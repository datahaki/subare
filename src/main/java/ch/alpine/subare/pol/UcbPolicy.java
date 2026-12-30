// code by jph
package ch.alpine.subare.pol;

import java.util.List;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.math.FairArg;
import ch.alpine.subare.util.StateAction;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.subare.val.VsInterface;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.sca.Sign;
import ch.alpine.tensor.sca.pow.Sqrt;

/** upper confidence bound is greedy except that it encourages
 * exploration if an action has not been encountered often relative to other actions */
public class UcbPolicy extends PolicyBase {
  public UcbPolicy(DiscreteModel discreteModel, QsaInterface qsa, StateActionCounter sac) {
    super(discreteModel, qsa, sac);
  }

  public UcbPolicy(DiscreteModel discreteModel, VsInterface vs, StateActionCounter sac) {
    super(discreteModel, vs, sac);
  }

  private List<Integer> getBestActions(Tensor state, Tensor actions) {
    Tensor va = Tensor.of(actions.stream() //
        .map(action -> getUpperConfidenceBound(state, action, qsa.value(state, action), sac)));
    return FairArg.max(va).options();
  }

  @Override
  public Tensor pdf(Tensor state) {
    Tensor actions = discreteModel.actions(state);
    if (Tensors.isEmpty(actions))
      return Tensors.unmodifiableEmpty();
    int n = actions.length();
    Tensor pdf = Array.zeros(n);
    List<Integer> best = getBestActions(state, actions);
    final int optimalCount = best.size();
    Scalar p = Rational.of(1, optimalCount);
    best.stream().forEach(i -> pdf.set(p, i));
    return pdf;
  }

  @Override // from PolicyBase
  public UcbPolicy copy() {
    return new UcbPolicy(discreteModel, qsa, sac);
  }

  public static Scalar getUpperConfidenceBound(Tensor state, Tensor action, Scalar qsaValue, StateActionCounter sac) {
    Tensor key = StateAction.key(state, action);
    Scalar Nta = RealScalar.of(sac.stateActionCount(key));
    if (Scalars.isZero(Nta))
      return DoubleScalar.POSITIVE_INFINITY;
    Scalar bias = Sqrt.FUNCTION.apply(RealScalar.of(sac.stateCount(state))).divide(Nta);
    Scalar sign = Sign.isPositive(qsaValue) //
        ? RealScalar.ONE
        : RealScalar.MINUS_ONE;
    return qsaValue.multiply((RealScalar.ONE.add(bias.multiply(sign))));
  }
}
