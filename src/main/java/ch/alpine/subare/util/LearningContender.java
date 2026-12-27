// code by jph
package ch.alpine.subare.util;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SmallModel;
import ch.alpine.subare.pol.EGreedyPolicy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.rate.ExplorationRate;
import ch.alpine.subare.td.Sarsa;
import ch.alpine.subare.val.DiscreteQsa;

/**  */
public record LearningContender(DiscreteModel monteCarloInterface, Sarsa sarsa, DiscreteQsa qsa) {
  /** @param monteCarloInterface
   * @param sarsa
   * @return */
  public static LearningContender sarsa(DiscreteModel monteCarloInterface, Sarsa sarsa) {
    return new LearningContender(monteCarloInterface, sarsa, sarsa.qsa());
  }

  // ---
  public void stepAndCompare(ExplorationRate explorationRate, int nstep, DiscreteQsa ref) {
    EGreedyPolicy policy = (EGreedyPolicy) PolicyType.EGREEDY.bestEquiprobable((SmallModel) monteCarloInterface, ref, sarsa.sac());
    policy.setExplorationRate(explorationRate);
    ExploringStarts.batch(monteCarloInterface, policy, nstep, sarsa);
  }

  public Infoline infoline(DiscreteQsa ref) {
    return Infoline.of((SmallModel) monteCarloInterface, ref, qsa);
  }
}
