// code by jph
package ch.alpine.subare.util;

import java.util.List;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.pol.StepDigest;

/** only suitable for models with all states as start states... */
public enum TabularSteps {
  ;
  /** parallel processing of batch of steps by given {@link StepDigest}s
   * 
   * @param discreteModel
   * @param sampleModel
   * @param stepDigests */
  public static void batch(DiscreteModel discreteModel, StepDigest... stepDigests) {
    List<StepDigest> list = List.of(stepDigests);
    TabularStepBatch tabularStepBatch = new TabularStepBatch(discreteModel);
    while (tabularStepBatch.hasNext()) {
      StepRecord stepRecord = tabularStepBatch.next();
      list.stream().forEach(stepDigest -> stepDigest.digest(stepRecord));
    }
  }
}
