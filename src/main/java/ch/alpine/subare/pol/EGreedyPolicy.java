// code by jph, fluric
package ch.alpine.subare.pol;

import java.util.List;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.math.FairArg;
import ch.alpine.subare.rate.ConstantExplorationRate;
import ch.alpine.subare.rate.ExplorationRate;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.subare.val.VsInterface;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.chq.AffineVectorQ;

/** E greedy chooses
 * one of the optimal actions with probability 1-p_explore
 * one of the suboptimal actions with probability p_explore
 * 
 * p.33 */
public class EGreedyPolicy extends PolicyBase {
  private ExplorationRate explorationRate;

  public EGreedyPolicy(DiscreteModel discreteModel, QsaInterface qsa, StateActionCounter sac) {
    super(discreteModel, qsa, sac);
    explorationRate = ConstantExplorationRate.of(0.1); // TODO magic const
  }

  public EGreedyPolicy(DiscreteModel discreteModel, VsInterface vs, StateActionCounter sac) {
    super(discreteModel, vs, sac);
    explorationRate = ConstantExplorationRate.of(0.1); // TODO magic const
  }

  public void setExplorationRate(ExplorationRate explorationRate) {
    this.explorationRate = explorationRate;
  }

  @Override
  public Tensor pdf(Tensor state) {
    Tensor actions = discreteModel.actions(state);
    if (Tensors.isEmpty(actions))
      return Tensors.unmodifiableEmpty();
    Tensor values = TensorMap.of(action -> qsa.value(state, action), actions);
    List<Integer> best = FairArg.max(values).options();
    final int n = actions.length();
    final int optimalCount = best.size();
    if (n == optimalCount) // this special case should be obsolete
      return ConstantArray.of(Rational.of(1, n), n);
    Scalar epsilon = explorationRate.epsilon(state, sac);
    Tensor pdf = Array.same(epsilon.divide(RealScalar.of(n - optimalCount)), n);
    Scalar p = RealScalar.ONE.subtract(epsilon).divide(RealScalar.of(optimalCount));
    best.stream().forEach(i -> pdf.set(p, i));
    AffineVectorQ.INSTANCE.require(pdf);
    return pdf;
  }

  @Override // from PolicyBase
  public EGreedyPolicy copy() {
    EGreedyPolicy eGreedyPolicy = new EGreedyPolicy(discreteModel, qsa, sac);
    eGreedyPolicy.setExplorationRate(explorationRate);
    return eGreedyPolicy;
  }
}
