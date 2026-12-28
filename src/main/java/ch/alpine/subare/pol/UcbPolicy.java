// code by jph
package ch.alpine.subare.pol;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.math.FairArg;
import ch.alpine.subare.math.Index;
import ch.alpine.subare.util.UcbUtils;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.subare.val.VsInterface;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

/** upper confidence bound is greedy except that it encourages
 * exploration if an action has not been encountered often relative to other actions */
class UcbPolicy extends PolicyBase {
  UcbPolicy(DiscreteModel discreteModel, QsaInterface qsa, StateActionCounter sac) {
    super(discreteModel, qsa, sac);
  }

  UcbPolicy(DiscreteModel discreteModel, VsInterface vs, StateActionCounter sac) {
    super(discreteModel, vs, sac);
  }

  @Override // from PolicyBase
  public Tensor getBestActions(Tensor state) {
    Tensor actions = discreteModel.actions(state);
    Tensor va = Tensor.of(actions.stream().parallel() //
        .map(action -> UcbUtils.getUpperConfidenceBound(state, action, qsa.value(state, action), sac)));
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

  @Override // from Policy
  public Scalar probability(Tensor state, Tensor action) {
    Tensor actions = getBestActions(state);
    return actions.stream().anyMatch(action::equals) // computational complexity is O(n)
        ? Rational.of(1, actions.length())
        : RealScalar.ZERO;
  }

  @Override // from PolicyBase
  public UcbPolicy copy() {
    return new UcbPolicy(discreteModel, qsa, sac);
  }
}
