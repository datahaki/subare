// code by fluric, jph
package ch.alpine.subare.math;

import java.io.Serializable;
import java.util.concurrent.ThreadLocalRandom;
import java.util.random.RandomGenerator;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.sca.Clips;

public class Cointoss implements Serializable {
  private static final Cointoss FAIR = new Cointoss(Rational.HALF);

  /** @param p_head in the interval [0, 1]
   * @return new instance of Cointoss with given probability p_head that {@link #isHead()} returns true
   * @throws Exception if given probability is not inside the unit interval */
  public static Cointoss of(Scalar p_head) {
    return new Cointoss(p_head);
  }

  public static Cointoss of(Number p_head) {
    return of(RealScalar.of(p_head));
  }

  /** Quote from Wikipedia:
   * "a fair coin is an idealized randomizing device with two states
   * (usually named "heads" and "tails") which are equally likely to occur."
   * 
   * @return new instance of Cointoss for which {@link #isHead()} returns true with probability 1/2 */
  public static Cointoss fair() {
    return FAIR;
  }

  // ---
  // private final Distribution distribution;
  private final double p_head;

  private Cointoss(Scalar p_head) {
    // distribution = BernoulliDistribution.of(p_head);
    Clips.unit().requireInside(p_head);
    this.p_head = p_head.number().doubleValue();
  }

  /** @param randomGenerator
   * @return true with probability p_head, i.e. whether the coin toss ended up with head */
  public boolean isHead(RandomGenerator randomGenerator) {
    // return RandomVariate.of(distribution, randomGenerator).equals(RealScalar.ONE);
    return randomGenerator.nextDouble() < p_head;
  }

  /** @return whether the coin toss ended up with head according to given p_head */
  public boolean isHead() {
    return isHead(ThreadLocalRandom.current());
  }
}
