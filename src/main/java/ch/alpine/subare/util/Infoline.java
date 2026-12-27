// code by jph
package ch.alpine.subare.util;

import ch.alpine.subare.api.FullDiscreteModel;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.DiscreteValueFunctions;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.sca.Chop;

public record Infoline(Scalar error, Scalar loss) {
  public static Infoline of(FullDiscreteModel discreteModel, DiscreteQsa ref, DiscreteQsa qsa) {
    return new Infoline( //
        DiscreteValueFunctions.distance(qsa, ref), //
        Loss.accumulation(discreteModel, DiscreteValueFunctions.numeric(ref), qsa));
  }

  public boolean isLossfree() {
    return Chop._10.isZero(loss);
  }

  public boolean isErrorFree() {
    return Chop._10.isZero(error);
  }

  public Tensor vector() {
    return Tensors.of(error, loss);
  }

  public Tensor indexedVector(int index) {
    return Tensors.of(RealScalar.of(index), error, loss);
  }

  @Override
  public final String toString() {
    return error.maps(DecimalForm._3) + " " + loss.maps(DecimalForm._3);
  }
}
