// code by jph
package ch.alpine.subnet.run;

@FunctionalInterface
public interface NetTrainListener {
  /** @param netTrain
   * @param epoch
   * @return whether to continue training */
  boolean epoch(NetTrain netTrain);
}
