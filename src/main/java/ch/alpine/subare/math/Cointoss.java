// code by fluric
package ch.alpine.subare.math;

import java.io.Serializable;
import java.util.concurrent.ThreadLocalRandom;
import java.util.random.RandomGenerator;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.BernoulliDistribution;

public class Cointoss implements Serializable {
  private static final Cointoss FAIR = new Cointoss(Rational.HALF);

  /** @param p_head in the interval [0, 1]
   * @return new instance of Coinflip with given probability p_head that {@link #isHead()} returns true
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
   * @return new instance of Coinflip for which {@link #isHead()} returns true with probability 1/2 */
  public static Cointoss fair() {
    return FAIR;
  }

  // ---
  private final Distribution distribution;

  private Cointoss(Scalar p_head) {
    distribution = BernoulliDistribution.of(p_head);
  }

  /** @param randomGenerator
   * @return true with probability p_head, i.e. whether the coin toss ended up with head */
  public boolean isHead(RandomGenerator randomGenerator) {
    return RandomVariate.of(distribution, randomGenerator).equals(RealScalar.ONE);
  }

  /** @return whether the coin toss ended up with head according to given p_head */
  public boolean isHead() {
    return isHead(ThreadLocalRandom.current());
  }
}
