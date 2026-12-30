// code by fluric
package ch.alpine.subare.analysis;

import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.mc.MonteCarloExploringStarts;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.QsaInterface;

class EpisodeMonteCarloTrial implements MonteCarloTrial {
  private final PolicyBase policy;
  private final MonteCarloExploringStarts mces;

  public EpisodeMonteCarloTrial(PolicyBase policy) {
    this.policy = policy;
    this.mces = new MonteCarloExploringStarts(policy.discreteModel());
  }

  @Override // from MonteCarloTrial
  public void executeBatch() {
    ExploringStarts.batch(policy, mces);
  }

  @Override // from MonteCarloTrial
  public DiscreteQsa qsa() {
    return mces.qsa();
  }

  @Override // from MonteCarloTrial
  public void digest(StepRecord stepRecord) {
    throw new UnsupportedOperationException();
  }

  @Override // from MonteCarloTrial
  public QsaInterface qsaInterface() {
    return qsa();
  }
}
