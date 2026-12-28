// code by jph
package ch.alpine.subare.util;

import java.util.List;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.epi.EpisodeDigest;
import ch.alpine.subare.epi.EpisodeInterface;
import ch.alpine.subare.pol.DequeDigest;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.StepDigest;

/** contains helper functions to launch batches of episodes
 * that satisfy the exploring starts condition and have them processed by
 * {@link StepDigest}, {@link DequeDigest}, or {@link EpisodeDigest} */
public enum ExploringStarts {
  ;
  public static int batch( //
      DiscreteModel discreteModel, Policy policy, EpisodeDigest episodeDigest) {
    ExploringStartsBatch exploringStartBatch = new ExploringStartsBatch(discreteModel);
    int episodes = 0;
    while (exploringStartBatch.hasNext()) {
      EpisodeInterface episodeInterface = exploringStartBatch.nextEpisode(policy);
      episodeDigest.digest(episodeInterface);
      ++episodes;
    }
    return episodes;
  }

  public static int batchWithReplay( //
      DiscreteModel discreteModel, Policy policy, EpisodeDigest... episodeDigest) {
    List<EpisodeDigest> list = List.of(episodeDigest);
    ExploringStartsBatch exploringStartBatch = new ExploringStartsBatch(discreteModel);
    int episodes = 0;
    while (exploringStartBatch.hasNext()) {
      EpisodeInterface episodeInterface = exploringStartBatch.nextEpisode(policy);
      EpisodeRecording episodeRecording = new EpisodeRecording(episodeInterface);
      list.stream().parallel() //
          .forEach(_episodeDigest -> _episodeDigest.digest(episodeRecording.replay()));
      ++episodes;
    }
    return episodes;
  }

  public static int batch( //
      DiscreteModel discreteModel, Policy policy, StepDigest... stepDigest) {
    StepExploringStarts stepExploringStarts = //
        new StepExploringStarts(discreteModel, stepDigest) {
          @Override
          public Policy batchPolicy(int batch) {
            return policy;
          }
        };
    while (stepExploringStarts.batchIndex() == 0)
      stepExploringStarts.nextEpisode();
    return stepExploringStarts.episodeIndex();
  }

  /** @param discreteModel
   * @param policy
   * @param nstep of deque (if nstep == 0 then deque contains a complete episode)
   * @param dequeDigest
   * @return */
  public static int batch( //
      DiscreteModel discreteModel, Policy policy, int nstep, DequeDigest... dequeDigest) {
    DequeExploringStarts dequeExploringStarts = //
        new DequeExploringStarts(discreteModel, nstep, dequeDigest) {
          @Override
          public Policy batchPolicy(int batch) {
            return policy;
          }
        };
    while (dequeExploringStarts.batchIndex() == 0)
      dequeExploringStarts.nextEpisode();
    return dequeExploringStarts.episodeIndex();
  }
}
