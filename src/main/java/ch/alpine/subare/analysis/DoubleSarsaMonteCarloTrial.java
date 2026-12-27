// code by fluric
package ch.alpine.subare.analysis;

import java.util.ArrayDeque;
import java.util.Deque;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SmallModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.pol.PolicyExt;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.rate.ConstantLearningRate;
import ch.alpine.subare.rate.LearningRate;
import ch.alpine.subare.td.DoubleSarsa;
import ch.alpine.subare.td.SarsaType;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.RealScalar;

class DoubleSarsaMonteCarloTrial implements MonteCarloTrial {
  public static MonteCarloTrial of(DiscreteModel monteCarloInterface, SarsaType sarsaType) {
    DiscreteQsa qsa1 = DiscreteQsa.build((SmallModel) monteCarloInterface);
    DiscreteQsa qsa2 = DiscreteQsa.build((SmallModel) monteCarloInterface);
    StateActionCounter sac1 = new DiscreteStateActionCounter();
    StateActionCounter sac2 = new DiscreteStateActionCounter();
    PolicyBase policy1 = PolicyType.EGREEDY.bestEquiprobable((SmallModel) monteCarloInterface, qsa1, sac1);
    PolicyBase policy2 = PolicyType.EGREEDY.bestEquiprobable((SmallModel) monteCarloInterface, qsa2, sac2);
    return new DoubleSarsaMonteCarloTrial(monteCarloInterface, sarsaType, //
        ConstantLearningRate.of(RealScalar.of(0.05)), qsa1, qsa2, sac1, sac2, policy1, policy2);
  }

  private final static int DIGEST_DEPTH = 1;
  // ---
  private final DiscreteModel monteCarloInterface;
  private final DoubleSarsa doubleSarsa;
  private final Deque<StepRecord> deque = new ArrayDeque<>();

  public DoubleSarsaMonteCarloTrial( //
      DiscreteModel monteCarloInterface, SarsaType sarsaType, //
      LearningRate learningRate, //
      DiscreteQsa qsa1, DiscreteQsa qsa2, //
      StateActionCounter sac1, StateActionCounter sac2, //
      PolicyExt policy1, PolicyExt policy2) {
    this.monteCarloInterface = monteCarloInterface;
    doubleSarsa = sarsaType.doubleSarsa((SmallModel) monteCarloInterface, //
        learningRate, qsa1, qsa2, sac1, sac2, policy1, policy2);
  }

  @Override // from MonteCarloTrial
  public void executeBatch() {
    Policy policy = doubleSarsa.getPolicy();
    ExploringStarts.batch(monteCarloInterface, policy, DIGEST_DEPTH, doubleSarsa);
  }

  @Override // from MonteCarloTrial
  public DiscreteQsa qsa() {
    return doubleSarsa.qsa();
  }

  @Override // from MonteCarloTrial
  public void digest(StepRecord stepRecord) {
    deque.add(stepRecord);
    if (!stepRecord.isTerminal()) {
      if (deque.size() == DIGEST_DEPTH) { // never true, if nstep == 0
        doubleSarsa.digest(deque);
        deque.poll();
      }
    } else {
      while (!deque.isEmpty()) {
        doubleSarsa.digest(deque);
        deque.poll();
      }
    }
  }

  @Override // from MonteCarloTrial
  public QsaInterface qsaInterface() {
    return qsa();
  }
}
