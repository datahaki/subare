// code by jph
package ch.alpine.subnet.reg;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;

public enum NetRegularizations {
  ;
  public static NetRegularization l2(Scalar lambda) {
    return Scalars.isZero(lambda) //
        ? NoRegularization.INSTANCE
        : new L2Regularization(lambda);
  }

  public static NetRegularization l2(Number number) {
    return l2(RealScalar.of(number));
  }

  public static NetRegularization create(Scalar l1, Scalar l2) {
    boolean z1 = Scalars.isZero(l1);
    boolean z2 = Scalars.isZero(l2);
    if (!z1 && !z2)
      return new ElasticRegularization(l1, l2);
    return null; // FIXME
  }
}
