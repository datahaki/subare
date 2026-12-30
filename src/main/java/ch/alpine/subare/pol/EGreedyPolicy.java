// code by jph, fluric
package ch.alpine.subare.pol;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.math.FairArg;
import ch.alpine.subare.math.Index;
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
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.chq.AffineVectorQ;

/** p.33 */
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
    Tensor bestActions = getBestActions(discreteModel, qsa, state);
    Index index = Index.build(bestActions);
    final int optimalCount = bestActions.length();
    final int nonOptimalCount = actions.length() - optimalCount;
    Scalar epsilon = explorationRate.epsilon(state, sac);
    // TODO check logic
    if (nonOptimalCount == 0) {
      int n = actions.length();
      return ConstantArray.of(Rational.of(1, n), n);
    }
    Tensor pdf = Tensor.of(discreteModel.actions(state).stream() //
        .map(action -> index.containsKey(action) //
            ? RealScalar.ONE.subtract(epsilon).divide(RealScalar.of(optimalCount))
            : epsilon.divide(RealScalar.of(nonOptimalCount))));
    AffineVectorQ.INSTANCE.require(pdf);
    return pdf;
  }

  @Override // from PolicyBase
  public EGreedyPolicy copy() {
    EGreedyPolicy eGreedyPolicy = new EGreedyPolicy(discreteModel, qsa, sac);
    eGreedyPolicy.setExplorationRate(explorationRate);
    return eGreedyPolicy;
  }

  private static Tensor getBestActions(DiscreteModel discreteModel, QsaInterface qsa, Tensor state) {
    Tensor actions = discreteModel.actions(state);
    Tensor va = TensorMap.of(action -> qsa.value(state, action), actions);
    FairArg fairArgMax = FairArg.max(va);
    return Tensor.of(fairArgMax.options().stream().map(actions::get));
  }
}
