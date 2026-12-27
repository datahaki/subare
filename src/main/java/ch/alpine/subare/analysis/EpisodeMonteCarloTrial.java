// code by fluric
package ch.alpine.subare.analysis;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SmallModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.mc.MonteCarloExploringStarts;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.QsaInterface;

class EpisodeMonteCarloTrial implements MonteCarloTrial {
  private final DiscreteModel monteCarloInterface;
  private final MonteCarloExploringStarts mces;
  private final PolicyBase policy;

  public EpisodeMonteCarloTrial(DiscreteModel monteCarloInterface, PolicyBase policy) {
    this.monteCarloInterface = monteCarloInterface;
    this.mces = new MonteCarloExploringStarts((SmallModel) monteCarloInterface);
    this.policy = policy;
  }

  @Override // from MonteCarloTrial
  public void executeBatch() {
    ExploringStarts.batch(monteCarloInterface, policy, mces);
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
