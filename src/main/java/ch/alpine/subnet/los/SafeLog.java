// code by jph
package ch.alpine.subnet.los;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.red.Max;
import ch.alpine.tensor.sca.Sign;
import ch.alpine.tensor.sca.exp.Log;

public enum SafeLog implements ScalarUnaryOperator {
  FUNCTION;

  private static final ScalarUnaryOperator MAX = Max.function(RealScalar.of(1e-15));

  @Override
  public Scalar apply(Scalar value) {
    return Log.FUNCTION.apply(MAX.apply(Sign.requirePositiveOrZero(value)));
  }
}
