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
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;

/** upper confidence bound is greedy except that it encourages
 * exploration if an action has not been encountered often relative to other actions */
public class UcbPolicy extends PolicyBase {
  // TODO make configurable
  private double exploration = 1;

  public UcbPolicy(DiscreteModel discreteModel, QsaInterface qsa, StateActionCounter sac) {
    super(discreteModel, qsa, sac);
  }

  public UcbPolicy(DiscreteModel discreteModel, VsInterface vs, StateActionCounter sac) {
    super(discreteModel, vs, sac);
  }

  public Scalar getUpperConfidenceBound(Tensor state, Tensor action) {
    long nsa = sac.stateActionCount(StateAction.key(state, action));
    if (nsa == 0)
      return DoubleScalar.POSITIVE_INFINITY;
    long ns = Math.max(1L, sac.stateCount(state));
    double bonus = exploration * Math.sqrt(Math.log(ns) / nsa);
    Scalar qsaValue = qsa.value(state, action);
    return qsaValue.add(RealScalar.of(bonus));
  }

  @Override
  public Tensor pdf(Tensor state) {
    Tensor actions = discreteModel.actions(state);
    if (Tensors.isEmpty(actions))
      return Tensors.unmodifiableEmpty();
    int n = actions.length();
    Tensor pdf = Array.zeros(n);
    Tensor va = Tensor.of(actions.stream() //
        .map(action -> getUpperConfidenceBound(state, action)));
    List<Integer> best = RobustArgMax.DEFAULT.list(va);
    final int optimalCount = best.size();
    Scalar p = Rational.of(1, optimalCount);
    for (int i : best)
      pdf.set(p, i);
    return pdf;
  }

  @Override // from PolicyBase
  public UcbPolicy copy() {
    return new UcbPolicy(discreteModel, qsa, sac);
  }
}
