// code by jph, fluric
package ch.alpine.subare.td;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SmallModel;
import ch.alpine.subare.pol.StateActionCounterSupplier;
import ch.alpine.subare.pol.TrueOnlineInterface;
import ch.alpine.subare.rate.LearningRate;
import ch.alpine.subare.util.StateAction;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.FeatureMapper;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.sca.Clips;

abstract class AbstractTrueOnlineSarsa implements TrueOnlineInterface, StateActionCounterSupplier {
  final DiscreteModel monteCarloInterface;
  final FeatureMapper featureMapper;
  final LearningRate learningRate;
  final SarsaEvaluation evaluationType;
  final Scalar gamma;
  final Scalar gamma_lambda;

  protected AbstractTrueOnlineSarsa(DiscreteModel monteCarloInterface, SarsaEvaluation evaluationType, //
      Scalar lambda, LearningRate learningRate, //
      FeatureMapper featureMapper) {
    this.monteCarloInterface = monteCarloInterface;
    this.evaluationType = evaluationType;
    this.gamma = monteCarloInterface.gamma();
    gamma_lambda = gamma.multiply(Clips.unit().requireInside(lambda));
    this.learningRate = learningRate;
    this.featureMapper = featureMapper;
  }

  /** Returns the Qsa according to the current feature weights.
   * Only use this function, when the state-action space is small enough. */
  @Override // from DiscreteQsaSupplier
  public final DiscreteQsa qsa() {
    SmallModel smallModel = (SmallModel) monteCarloInterface;
    DiscreteQsa qsa = DiscreteQsa.build(smallModel);
    for (Tensor state : smallModel.states())
      for (Tensor action : smallModel.actions(state)) {
        Tensor stateActionPair = StateAction.key(state, action);
        qsa.assign(state, action, (Scalar) featureMapper.getFeature(stateActionPair).dot(getW()));
      }
    return qsa;
  }

  public abstract Tensor getW();
}
