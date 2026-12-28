// code by fluric
package ch.alpine.subare.analysis;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.rate.ConstantLearningRate;
import ch.alpine.subare.rate.LearningRate;
import ch.alpine.subare.td.SarsaType;
import ch.alpine.subare.td.TrueOnlineSarsa;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.util.ExactFeatureMapper;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.util.FeatureWeight;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.FeatureMapper;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

class TrueOnlineMonteCarloTrial implements MonteCarloTrial {
  // TODO make configurable
  private static final Scalar ALPHA = RealScalar.of(0.05);
  private static final Scalar LAMBDA = RealScalar.of(0.3);

  public static MonteCarloTrial of(DiscreteModel discreteModel, SarsaType sarsaType) {
    FeatureMapper featureMapper = ExactFeatureMapper.of(discreteModel);
    QsaInterface qsa = DiscreteQsa.build(discreteModel);
    StateActionCounter sac = new DiscreteStateActionCounter();
    return new TrueOnlineMonteCarloTrial(discreteModel, sarsaType, featureMapper, ConstantLearningRate.of(ALPHA), new FeatureWeight(featureMapper), sac,
        PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac));
  }

  // ---
  private final DiscreteModel discreteModel;
  private final TrueOnlineSarsa trueOnlineSarsa;
  private final PolicyBase policy;

  private TrueOnlineMonteCarloTrial(DiscreteModel discreteModel, SarsaType sarsaType, //
      FeatureMapper featureMapper, LearningRate learningRate, FeatureWeight w, StateActionCounter sac, PolicyBase policy) {
    this.discreteModel = discreteModel;
    this.policy = policy;
    trueOnlineSarsa = sarsaType.trueOnline(discreteModel, LAMBDA, featureMapper, learningRate, w, sac, policy);
  }

  @Override // from MonteCarloTrial
  public void executeBatch() {
    policy.setQsa(trueOnlineSarsa.qsaInterface());
    ExploringStarts.batch(discreteModel, policy, trueOnlineSarsa);
  }

  @Override // from MonteCarloTrial
  public DiscreteQsa qsa() {
    return trueOnlineSarsa.qsa();
  }

  @Override // from MonteCarloTrial
  public void digest(StepRecord stepRecord) {
    trueOnlineSarsa.digest(stepRecord);
  }

  @Override // from MonteCarloTrial
  public QsaInterface qsaInterface() {
    return trueOnlineSarsa.qsaInterface();
  }
}
