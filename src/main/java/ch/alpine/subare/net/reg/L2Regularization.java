// code by jph
package ch.alpine.subare.net.reg;

import java.io.Serializable;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.sca.AbsSquared;
import ch.alpine.tensor.sca.Sign;

/** possibly in gradient */
public record L2Regularization(Scalar lambda) implements NetRegularization, Serializable {
  public static NetRegularization of(Scalar lambda) {
    if (Scalars.isZero(lambda))
      return NoRegularization.INSTANCE;
    return new L2Regularization(lambda);
  }

  public static NetRegularization of(Number number) {
    return of(RealScalar.of(number));
  }

  public L2Regularization {
    Sign.requirePositiveOrZero(lambda);
  }

  @Override
  public Scalar penalty(boolean decayInLoss, Tensor weights) {
    return decayInLoss //
        ? Flatten.scalars(weights) //
            .map(AbsSquared.FUNCTION) //
            .reduce(Scalar::add) //
            .orElseThrow() //
            .multiply(lambda) //
            .multiply(Rational.HALF)
        : RealScalar.ZERO;
  }

  @Override
  public Tensor gradient(boolean decayInLoss, Tensor weights) {
    return decayInLoss //
        ? weights.multiply(lambda)
        : weights.maps(Scalar::zero);
  }

  @Override
  public Tensor sneakDecay(boolean decayInLoss, Tensor weights) {
    return decayInLoss //
        ? weights.maps(Scalar::zero)
        : weights.multiply(lambda);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("L2", lambda);
  }
}
