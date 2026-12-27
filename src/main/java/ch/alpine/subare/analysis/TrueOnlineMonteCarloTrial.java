// code by fluric
package ch.alpine.subare.analysis;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SmallModel;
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

  public static MonteCarloTrial of(DiscreteModel monteCarloInterface, SarsaType sarsaType) {
    FeatureMapper featureMapper = ExactFeatureMapper.of((SmallModel) monteCarloInterface);
    QsaInterface qsa = DiscreteQsa.build((SmallModel) monteCarloInterface);
    StateActionCounter sac = new DiscreteStateActionCounter();
    return new TrueOnlineMonteCarloTrial(monteCarloInterface, sarsaType, featureMapper, ConstantLearningRate.of(ALPHA), new FeatureWeight(featureMapper), sac,
        PolicyType.EGREEDY.bestEquiprobable((SmallModel) monteCarloInterface, qsa, sac));
  }

  // ---
  private final DiscreteModel monteCarloInterface;
  private final TrueOnlineSarsa trueOnlineSarsa;
  private final PolicyBase policy;

  private TrueOnlineMonteCarloTrial(DiscreteModel monteCarloInterface, SarsaType sarsaType, //
      FeatureMapper featureMapper, LearningRate learningRate, FeatureWeight w, StateActionCounter sac, PolicyBase policy) {
    this.monteCarloInterface = monteCarloInterface;
    this.policy = policy;
    trueOnlineSarsa = sarsaType.trueOnline(monteCarloInterface, LAMBDA, featureMapper, learningRate, w, sac, policy);
  }

  @Override // from MonteCarloTrial
  public void executeBatch() {
    policy.setQsa(trueOnlineSarsa.qsaInterface());
    ExploringStarts.batch(monteCarloInterface, policy, trueOnlineSarsa);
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
