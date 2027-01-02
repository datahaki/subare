// code by jph
package ch.alpine.subare.pol;

import java.util.List;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.math.RobustArgMax;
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
    return RobustArgMax.DEFAULT.list(va);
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
// public class UcbPolicy extends PolicyBase {
// private final double exploration;
//
// public UcbPolicy(DiscreteModel discreteModel, QsaInterface qsa, StateActionCounter sac) {
// this(discreteModel, qsa, sac, 1.0);
// }
//
// public UcbPolicy(DiscreteModel discreteModel, QsaInterface qsa, StateActionCounter sac, double exploration) {
// super(discreteModel, qsa, sac);
// this.exploration = exploration;
// }
//
// public UcbPolicy(DiscreteModel discreteModel, VsInterface vs, StateActionCounter sac) {
// this(discreteModel, vs, sac, 1.0);
// }
//
// public UcbPolicy(DiscreteModel discreteModel, VsInterface vs, StateActionCounter sac, double exploration) {
// super(discreteModel, vs, sac);
// this.exploration = exploration;
// }
//
// private List<Integer> getBestActions(Tensor state, Tensor actions) {
// Tensor va = Tensor.of(actions.stream()
// .map(action -> getUpperConfidenceBound(state, action, qsa.value(state, action), sac, exploration)));
// return FairArg.max(va).options();
// }
//
// @Override
// public Tensor pdf(Tensor state) {
// Tensor actions = discreteModel.actions(state);
// if (Tensors.isEmpty(actions))
// return Tensors.unmodifiableEmpty();
// List<Integer> best = getBestActions(state, actions);
// Tensor pdf = Array.zeros(actions.length());
// Scalar p = Rational.of(1, best.size());
// for (int i : best)
// pdf.set(p, i);
// return pdf;
// }
//
// @Override // from PolicyBase
// public UcbPolicy copy() {
// return qsa != null
// ? new UcbPolicy(discreteModel, qsa, sac, exploration)
// : new UcbPolicy(discreteModel, vs, sac, exploration);
// }
//
// public static Scalar getUpperConfidenceBound(
// Tensor state, Tensor action, Scalar qsaValue, StateActionCounter sac, double exploration) {
// long nsa = sac.stateActionCount(StateAction.key(state, action));
// if (nsa == 0)
// return DoubleScalar.POSITIVE_INFINITY;
// long ns = Math.max(1L, sac.stateCount(state));
// double bonus = exploration * Math.sqrt(Math.log(ns) / nsa);
// return qsaValue.add(RealScalar.of(bonus));
// }
// }
