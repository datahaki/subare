// code by jph
package ch.alpine.subare.pol;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.math.FairArg;
import ch.alpine.subare.math.Index;
import ch.alpine.subare.util.StateAction;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.subare.val.VsInterface;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.sca.Sign;
import ch.alpine.tensor.sca.pow.Sqrt;

/** upper confidence bound is greedy except that it encourages
 * exploration if an action has not been encountered often relative to other actions */
public class UcbPolicy extends PolicyBase {
  UcbPolicy(DiscreteModel discreteModel, QsaInterface qsa, StateActionCounter sac) {
    super(discreteModel, qsa, sac);
  }

  UcbPolicy(DiscreteModel discreteModel, VsInterface vs, StateActionCounter sac) {
    super(discreteModel, vs, sac);
  }

  private Tensor getBestActions(Tensor state) {
    Tensor actions = discreteModel.actions(state);
    Tensor va = Tensor.of(actions.stream().parallel() //
        .map(action -> UcbPolicy.getUpperConfidenceBound(state, action, qsa.value(state, action), sac)));
    FairArg fairArg = FairArg.max(va);
    return Tensor.of(fairArg.options().stream().map(actions::get));
  }

  @Override
  public Tensor pdf(Tensor state) {
    Tensor bestActions = getBestActions(state);
    Index index = Index.build(bestActions);
    final int optimalCount = bestActions.length();
    Tensor actions = discreteModel.actions(state);
    return Tensor.of(actions.stream() //
        .map(action -> index.containsKey(action) //
            ? Rational.of(1, optimalCount)
            : RealScalar.ZERO), //
        actions.length());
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
