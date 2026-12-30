// code by fluric
package ch.alpine.subare.math;

import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import ch.alpine.extern.Serialization;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.sca.Chop;

class CointossTest {
  @Test
  void testProbabilityDistribution() {
    Scalar headProbability0 = RealScalar.of(0.1);
    Scalar headProbability1 = RealScalar.of(0.5);
    Scalar headProbability2 = RealScalar.of(0.9);
    Cointoss coinflip0 = Cointoss.of(headProbability0);
    Cointoss coinflip1 = Cointoss.of(headProbability1);
    Cointoss coinflip2 = Cointoss.of(headProbability2);
    int[] counters = { 0, 0, 0 };
    int rounds = 100000;
    // Stream.generate(()->1).limit(100_000).filter(i->coinflip0.tossHead()).count();
    for (int i = 0; i < rounds; ++i) {
      counters[0] += coinflip0.isHead() ? 1 : 0;
      counters[1] += coinflip1.isHead() ? 1 : 0;
      counters[2] += coinflip2.isHead() ? 1 : 0;
    }
    Chop._02.requireClose(Rational.of(counters[0], rounds), headProbability0);
    Chop._02.requireClose(Rational.of(counters[1], rounds), headProbability1);
    Chop._02.requireClose(Rational.of(counters[2], rounds), headProbability2);
  }

  @Test
  void testInstances() {
    assertSame(Cointoss.fair(), Cointoss.fair());
  }

  @Test
  void testSerial() {
    Serialization.copy(Cointoss.of(Rational.of(3, 5)));
    Serialization.copy(Cointoss.of(0.2));
    Serialization.copy(Cointoss.of(0));
    Serialization.copy(Cointoss.of(1));
  }

  @Test
  void testFail() {
    assertThrows(Exception.class, () -> Cointoss.of(RealScalar.of(-0.1)));
    assertThrows(Exception.class, () -> Cointoss.of(RealScalar.of(1.1)));
  }
}
