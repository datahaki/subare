// code by jph
package ch.alpine.subare.util;

import java.util.ArrayDeque;
import java.util.concurrent.ThreadLocalRandom;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.epi.EpisodeInterface;
import ch.alpine.subare.mc.MonteCarloEpisode;
import ch.alpine.subare.pol.Policy;
import ch.alpine.tensor.Tensor;

public enum EpisodeKickoff {
  ;
  public static EpisodeInterface single(Policy policy) {
    DiscreteModel discreteModel = policy.discreteModel();
    Tensor starts = discreteModel.startStates();
    Tensor start = starts.get(ThreadLocalRandom.current().nextInt(starts.length()));
    return single(policy, start);
  }

  public static EpisodeInterface single(Policy policy, Tensor start) {
    // if (discreteModel.isTerminal(start))
    // throw new IllegalStateException();
    return new MonteCarloEpisode(policy, start, new ArrayDeque<>());
  }
}
