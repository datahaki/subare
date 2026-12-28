// code by jph
package ch.alpine.subare.util;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.EGreedyPolicy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.rate.ExplorationRate;
import ch.alpine.subare.td.Sarsa;
import ch.alpine.subare.val.DiscreteQsa;

/**  */
public record LearningContender(DiscreteModel discreteModel, Sarsa sarsa, DiscreteQsa qsa) {
  /** @param discreteModel
   * @param sarsa
   * @return */
  public static LearningContender sarsa(DiscreteModel discreteModel, Sarsa sarsa) {
    return new LearningContender(discreteModel, sarsa, sarsa.qsa());
  }

  // ---
  public void stepAndCompare(ExplorationRate explorationRate, int nstep, DiscreteQsa ref) {
    EGreedyPolicy policy = (EGreedyPolicy) PolicyType.EGREEDY.bestEquiprobable(discreteModel, ref, sarsa.sac());
    policy.setExplorationRate(explorationRate);
    ExploringStarts.batch(discreteModel, policy, nstep, sarsa);
  }

  public Infoline infoline(DiscreteQsa ref) {
    return Infoline.of(discreteModel, ref, qsa);
  }
}
